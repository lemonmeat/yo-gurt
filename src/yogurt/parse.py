"""Understand what people say with a language model, and turn it into a recipe plan.

Each question goes to the models listed for it in config slm (models_for), tried in order until one answers: a
hosted model on OpenRouter, or the local one on any Ollama-compatible server (Ollama on the laptop or Pi,
hailo-ollama on an AI HAT+ 2). Two questions, each answered in a fixed JSON shape:

parse_command  an order ("Gurt, a mocha with extra sugar for her"): which drink from the menu (config menu), any
               changes to how much of an ingredient goes in, and the word the speaker used for who gets it ("me",
               "him", ...). Mapping that word to "the speaker" or "someone else" is then a plain lookup, which small
               models get wrong far less often than deciding it themselves. A sentence that says which cup holds
               what is recognised as such ("layout"), so the cups can be described at any time.
parse_layout   which cup holds what ("the milk is on the left, then chocolate, then sugar, coffee is not
               provided"): each ingredient or the "target" cup (the one the drink is made in) as it is mentioned,
               with its position word ("left", "middle", "second", "next", "missing", ...). The model only tags
               what each mention says; Layout.cups places them once the number of cups on the table is known (a
               1B model asked for the cups in left-to-right order got the order wrong in half of the sentences).

plan_recipe is plain code: the drink's amounts, what the cups hold, and the fixed pouring order give the pours to
make and the target cup, or the reason the drink cannot be made.
"""

import json
import logging
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field

from . import config

log = logging.getLogger(__name__)

INGREDIENTS = ("coffee", "milk", "chocolate", "sugar")
LEVELS = ("none", "little", "normal", "lots")   # how much of an ingredient; the seconds per level are in config pour
CHANGES = ("same", *LEVELS)                     # an order's change to the menu's amount ("same": as the menu says)

ORDER_SYSTEM = """You read one sentence that a person said to a robot arm named Gurt. The robot makes drinks \
by pouring ingredients (coffee, milk, chocolate, sugar) into a cup, then hands the cup to a person. The sentence \
comes from a speech recogniser, so it may contain small mistakes, and the robot's name ("Gurt", "Yo Gurt", \
"Yogurt") may appear at the start.

Reply with JSON:
- "request": "drink" if the person wants a drink made, given or brought to somebody. "layout" if the person says \
which cup holds which ingredient, or that the cups were moved. "nothing" for anything else: other requests, \
greetings, thanks, small talk, unclear words, cancelling, or only the robot's name.
- "drink": the drink asked for, one of: {drinks}. If no drink is named but ingredients are, "custom". If no \
drink is asked for, "none".
- "coffee", "milk", "chocolate", "sugar": "same" unless the sentence changes how much of it goes in: "none" (no, \
without), "little" (a little, a bit, less, light), "normal" (some, with, regular), "lots" (a lot, extra, more, \
double, strong).
- "recipient": the word or words in the sentence that say who gets the drink, copied exactly, for example "me", \
"him", "her", "us", "my friend", "Sarah". If the sentence does not say who, write "me"."""

ORDER_EXAMPLES = [
    ("make me a latte", dict(request="drink", drink="latte", recipient="me")),
    ("gurt, a mocha for him please", dict(request="drink", drink="mocha", recipient="him")),
    ("can I have a coffee with extra sugar", dict(request="drink", drink="coffee", sugar="lots", recipient="I")),
    ("give her a hot chocolate with no milk", dict(request="drink", drink="hot chocolate", milk="none",
                                                   recipient="her")),
    ("milk and a little sugar for my sister", dict(request="drink", drink="custom", milk="normal", sugar="little",
                                                   recipient="my sister")),
    ("a strong coffee with milk and sugar", dict(request="drink", drink="coffee", coffee="lots", milk="normal",
                                                 sugar="normal", recipient="me")),
    ("chocolate milk for us", dict(request="drink", drink="custom", milk="normal", chocolate="normal",
                                   recipient="us")),
    ("the milk is on the left and the coffee on the right", dict(request="layout", drink="none", recipient="me")),
    ("I moved the cups", dict(request="layout", drink="none", recipient="me")),
    ("what time is it", dict(request="nothing", drink="none", recipient="me")),
    ("hello there", dict(request="nothing", drink="none", recipient="me")),
]

WHERE = ("left", "right", "middle", "first", "second", "third", "fourth", "next", "missing")
SLOTS = {"left": 0, "first": 0, "second": 1, "third": 2, "fourth": 3}   # positions counted from the left
ORDINALS = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth"]

LAYOUT_SYSTEM = """You read one sentence that a person said to a robot arm. On the table in front of the robot \
stand cups that all look the same. The sentence says which cup holds which ingredient (coffee, milk, chocolate, \
sugar), and maybe which cup is the empty one the drink is made in (the "target", "empty" or "my" cup). The \
sentence comes from a speech recogniser, so it may contain small mistakes.

Reply with JSON: "mentions", one entry for each ingredient or cup the sentence talks about, in the order they \
are said, each with:
- "what": coffee, milk, chocolate, sugar, or target (the empty cup the drink is made in).
- "where": where the sentence puts it: "left", "right", "middle", "first", "second", "third", "fourth" (counted \
from the left), "next" (the cup to the right of the one mentioned before it: "then", "next to it", or the next \
item of a list), or "missing" if the sentence says it is not there ("no coffee", "coffee is not provided")."""

LAYOUT_EXAMPLES = [
    ("the milk is on the left, then chocolate, then sugar, and coffee is not provided",
     [("milk", "left"), ("chocolate", "next"), ("sugar", "next"), ("coffee", "missing")]),
    ("coffee on the right, the empty cup in the middle, milk on the left",
     [("coffee", "right"), ("target", "middle"), ("milk", "left")]),
    ("from the left: sugar, milk, coffee", [("sugar", "left"), ("milk", "next"), ("coffee", "next")]),
    ("the second cup has chocolate and the first one is my cup, there's no sugar",
     [("chocolate", "second"), ("target", "first"), ("sugar", "missing")]),
    ("left to right we have chocolate, coffee, the empty cup and milk",
     [("chocolate", "left"), ("coffee", "next"), ("target", "next"), ("milk", "next")]),
    ("the empty one is on the left, then sugar, then coffee",
     [("target", "left"), ("sugar", "next"), ("coffee", "next")]),
]


# Words that name each ingredient: an order's change to an ingredient counts only if the sentence names it (the 1B
# model sometimes changes an ingredient nobody mentioned, e.g. "a latte with extra sugar" -> milk "normal").
NAMED = {"coffee": ("coffee", "espresso", "strong", "weak"), "milk": ("milk", "milky", "black", "cream"),
         "chocolate": ("chocolate", "cocoa"), "sugar": ("sugar", "sweet", "sugary")}

# Recipient words that mean "the person who spoke". Anything else is somebody else.
SELF_WORDS = {"", "me", "i", "us", "we", "myself", "ourselves", "my", "mine", "here", "over here", "my hand"}


@dataclass
class Command:
    text: str
    kind: str                   # "drink", "layout" or "nothing"
    recipient: str = "speaker"  # "speaker" or "someone_else"
    recipient_words: str = ""   # what the model picked out of the sentence, e.g. "him"
    drink: str = "none"         # a menu name, "custom" or "none"
    changes: dict[str, str] = field(default_factory=dict)   # ingredient -> level, where the order changes the menu
    model: str = ""             # the language model that answered ("": none was asked)


@dataclass
class Layout:
    text: str
    mentions: list[tuple[str, str]]   # (ingredient or "target", one of WHERE), in the order they were said
    model: str = ""                   # the language model that answered ("": the word rules read it)

    @property
    def missing(self) -> list[str]:
        return [what for what, where in self.mentions if where == "missing"]

    def cups(self, count: int) -> list[str] | str:
        """What each of `count` cups holds, left to right ("unknown" where nothing was said); or, in words, why
        the sentence does not fit that many cups.

        Every mention is a condition on where its cup stands, and they are solved together, in any order they were
        said: "left"/"first".."fourth" fix a place, "right" is the last cup, "next" is just right of the cup
        mentioned before it, "middle" is the centre cup (with an even number of cups, either of the two central
        ones). "Milk on the left then coffee, the target is on the right, and the sugar is in the middle" with four
        cups: milk 1st, coffee 2nd, target 4th, so the sugar is the middle cup left over, the 3rd. Every arrangement
        that meets all the conditions is found; if they disagree about a cup, the answer is the question."""
        placed = [(what, where) for what, where in self.mentions if where != "missing"]
        if len(placed) > count:
            return f"{len(placed)} cups were described but I see {count}"
        centre = {count // 2} if count % 2 else {count // 2 - 1, count // 2}

        def options(where: str) -> set[int]:
            if where == "right":
                return {count - 1}
            if where == "middle":
                return centre - {0, count - 1}
            return {SLOTS[where]} & set(range(count)) if where in SLOTS else set(range(count))

        for what, where in placed:
            if where != "next" and not options(where):
                return (f"there is no middle cup among {count}" if where == "middle" else
                        f"I see {count} cup{'s' if count != 1 else ''}, so the {what} cannot be {where}")
        found: list[list[int]] = []

        def place(i: int, taken: list[int]) -> None:   # every arrangement, mentions in the order said
            if i == len(placed):
                found.append(list(taken))
                return
            where = placed[i][1]
            if where == "next":
                spots = {taken[-1] + 1} if taken else {0}   # "next" first of all: counting from the left
            else:
                spots = options(where)
            for spot in sorted(spots):
                if 0 <= spot < count and spot not in taken:
                    place(i + 1, taken + [spot])

        place(0, [])
        if not found:
            said = ", ".join(f"{what} {where}" for what, where in placed)
            return f"what was said ({said}) does not fit the {count} cups I see"
        unsure = [(placed[i][0], sorted({f[i] for f in found})) for i in range(len(placed))
                  if len({f[i] for f in found}) > 1]
        if unsure:
            what, spots = unsure[0]
            return (f"I cannot tell where the {what} is: it could be the "
                    + " or the ".join(ORDINALS[k] for k in spots) + f" of {count} cups")
        cups = ["unknown"] * count
        for (what, _), spot in zip(placed, found[0]):
            cups[spot] = what
        return cups


@dataclass
class Plan:
    pours: list[tuple[str, str, int]]   # (ingredient, level, cup position from the left), in pouring order
    target: int                          # the cup the drink is made in (position from the left)
    target_guessed: bool                 # nobody named it: it is the one cup left over
    skipped: list[str]                   # ingredients the drink wants that are not on the table


OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_KEYS = ("OPENROUTER_API", "OPENROUTER_API_KEY")   # the key's name in .env or the environment


@dataclass(frozen=True)
class LanguageModel:
    """One model that can answer: on an Ollama-compatible server at url, or on OpenRouter (url "")."""
    name: str           # "gemma3:1b", "google/gemini-2.5-flash-lite", ...
    url: str = ""
    timeout_s: float = 60

    def ask(self, messages: list[dict], schema: dict, num_predict: int) -> dict:
        """The JSON this model answers. Blocking: call it from a worker thread."""
        if self.url:
            body = {"model": self.name, "messages": messages, "stream": False, "format": schema,
                    "options": {"temperature": 0, "num_predict": num_predict}, "keep_alive": "1h"}
            request = urllib.request.Request(f"{self.url}/api/chat", json.dumps(body).encode(),
                                             {"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                    return json.loads(json.loads(response.read())["message"]["content"])
            except Exception as e:
                raise RuntimeError(f"{e} - is Ollama running at {self.url} and has `ollama pull {self.name}` been "
                                   f"done?") from e
        key = next((k for name in OPENROUTER_KEYS if (k := config.secret(name))), "")
        if not key:
            raise RuntimeError(f"no OpenRouter key: put {OPENROUTER_KEYS[0]}=<key> in .env")
        body = {"model": self.name, "messages": messages, "temperature": 0, "max_tokens": num_predict,
                "response_format": {"type": "json_schema",
                                    "json_schema": {"name": "answer", "strict": True, "schema": _strict(schema)}},
                "provider": {"require_parameters": True, "sort": "latency"}}
        request = urllib.request.Request(OPENROUTER_URL, json.dumps(body).encode(),
                                         {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                text = json.loads(response.read())["choices"][0]["message"]["content"].strip()
        except urllib.error.HTTPError as e:   # 402: the key's credit is used up
            raise RuntimeError(f"OpenRouter said {e.code}: {e.read().decode(errors='replace')[:200]}") from e
        except Exception as e:
            raise RuntimeError(f"OpenRouter did not answer ({e})") from e
        return json.loads(text.removeprefix("```json").removesuffix("```"))


def _strict(schema):
    """OpenRouter's strict JSON schemas want every object closed."""
    if isinstance(schema, dict):
        closed = {k: _strict(v) for k, v in schema.items()}
        if closed.get("type") == "object":
            closed["additionalProperties"] = False
        return closed
    return [_strict(v) for v in schema] if isinstance(schema, list) else schema


def models_for(slm: dict, step: str) -> list[LanguageModel]:
    """The models config slm lists for a step ("order", "layout"), in the order to try them: "local" is the
    Ollama model (slm.model at slm.url), "openrouter:<model id>" a model on OpenRouter. Default: only "local"."""
    models = []
    for choice in slm.get(step) or ["local"]:
        if choice == "local":
            models.append(LanguageModel(slm["model"], slm["url"], slm.get("timeout_s", 60)))
        elif choice.startswith("openrouter:"):
            models.append(LanguageModel(choice.removeprefix("openrouter:"), "", slm.get("api_timeout_s", 5)))
        else:
            raise SystemExit(f"slm.{step}: '{choice}' is neither 'local' nor 'openrouter:<model id>'")
    return models


def _ask(messages: list[dict], schema: dict, models: list[LanguageModel], num_predict: int) -> tuple[dict, str]:
    """The JSON the first model that answers gives, and that model's name. Raises RuntimeError if none answers."""
    failed = []
    for model in models:
        try:
            answer = model.ask(messages, schema, num_predict)
        except (RuntimeError, ValueError, KeyError, IndexError) as e:   # ValueError: not JSON
            failed.append(f"{model.name}: {e}")
            log.warning("language model %s failed: %s", model.name, e)
            continue
        return answer, model.name
    raise RuntimeError("no language model answered (" + "; ".join(failed) + ")")


def _chat(system: str, examples: list[tuple[str, dict]], text: str) -> list[dict]:
    messages = [{"role": "system", "content": system}]
    for said, answer in examples:
        messages += [{"role": "user", "content": said}, {"role": "assistant", "content": json.dumps(answer)}]
    return messages + [{"role": "user", "content": text}]


def parse_command(text: str, models: list[LanguageModel], drinks: list[str]) -> Command:
    """What was asked for. drinks: the menu's drink names. Raises RuntimeError if no model answers."""
    if not text.strip():
        return Command(text, "nothing")
    names = [*drinks, "custom", "none"]
    schema = {"type": "object", "required": ["request", "drink", *INGREDIENTS, "recipient"], "properties": {
        "request": {"type": "string", "enum": ["drink", "layout", "nothing"]},
        "drink": {"type": "string", "enum": names},
        **{i: {"type": "string", "enum": list(CHANGES)} for i in INGREDIENTS},
        "recipient": {"type": "string"}}}
    examples = [(said, {"request": a["request"], "drink": a["drink"], **{i: a.get(i, "same") for i in INGREDIENTS},
                        "recipient": a["recipient"]})
                for said, a in ORDER_EXAMPLES if a["drink"] in names]
    system = ORDER_SYSTEM.format(drinks=", ".join(f'"{d}"' for d in drinks))
    answer, model = _ask(_chat(system, examples, text), schema, models, 80)
    words = str(answer.get("recipient", "")).strip()
    if words.lower() not in text.lower():  # the model must copy the word from the sentence, not invent one
        words = ""
    is_self = re.sub(r"[^a-z ]", "", words.lower()).strip() in SELF_WORDS
    kind = answer.get("request") if answer.get("request") in ("drink", "layout") else "nothing"
    drink = answer.get("drink") if answer.get("drink") in names else "none"
    said = text.lower()
    changes = {i: answer[i] for i in INGREDIENTS if answer.get(i) in LEVELS and any(w in said for w in NAMED[i])}
    if kind == "drink" and drink == "none" and not changes:
        kind = "nothing"   # "make me something": nothing to go on
    return Command(text, kind, "speaker" if is_self else "someone_else", words, drink, changes, model)


# Plain word rules for the usual ways of saying the layout (read_layout); the language model is asked only when
# they cannot place every cup mentioned. (gemma3:1b read "Milk on left, then coffee, then sugar, then target" as
# target "left", 2026-12-11.)
LAYOUT_WORDS = {"coffee": ("coffee", "espresso"), "milk": ("milk", "cream"), "chocolate": ("chocolate", "cocoa"),
                "sugar": ("sugar",), "target": ("target", "empty", "my cup", "my one", "mine")}
PLACE_WORDS = {"left": ("left",), "right": ("right", "last"), "middle": ("middle", "center", "centre"),
               "first": ("first", "1st"), "second": ("second", "2nd"), "third": ("third", "3rd"),
               "fourth": ("fourth", "4th")}
MISSING_WORDS = ("no", "not", "missing", "without", "isn't", "isnt", "aren't", "don't", "none", "out of")
LIST_FROM_LEFT = re.compile(r"\b(from (the )?left( to (the )?right)?|(going )?left to right)\b")


def _words(clause: str, words) -> list[str]:
    return [w for w in words if re.search(rf"(?<![a-z']){re.escape(w)}(?![a-z'])", clause)]


def read_layout(text: str) -> Layout | None:
    """The layout by plain word rules, or None when they cannot tell (then the language model is asked).

    The sentence is cut at commas, "and", "then", "next" and "followed by"; each piece names one cup and says
    where it is (left, right, middle, first..fourth), that it is missing (no, not ...), or nothing: then it is the
    next cup to the right of the one before ("Milk on left, then coffee, then sugar, then target"). "From the left:
    a, b, c" and "left to right a, b, c" list cups in order. A place said on its own ("on the left, milk") goes with
    the cup in the next piece."""
    said = text.lower().replace("\u2019", "'")
    pieces = re.split(r"[,;:.]|\band then\b|\bthen\b|\bnext\b|\bfollowed by\b|\band\b", said)
    mentions, pending, started = [], None, False
    for piece in pieces:
        listed = bool(LIST_FROM_LEFT.search(piece))
        if listed:
            piece = LIST_FROM_LEFT.sub(" ", piece)
        if re.search(r"\bright to left\b|\bfrom (the )?right\b", piece):
            return None   # counted from the right: "next" would mean the other way
        whats = [what for what, words in LAYOUT_WORDS.items() if _words(piece, words)]
        places = [where for where, words in PLACE_WORDS.items() if _words(piece, words)]
        missing = bool(_words(piece, MISSING_WORDS))
        if listed:
            pending = "left"
        if len(whats) > 1 or len(places) > 1:
            return None
        if not whats:
            if places and not missing:
                pending = places[0]   # "on the left, milk"
            continue
        what = whats[0]
        if missing:
            where = "missing"
        elif places:
            where = places[0]
        elif pending:
            where = pending
        elif started:
            where = "next"
        else:
            return None   # the first cup named, with no place: let the model judge
        pending, started = None, True
        if any(w == what for w, _ in mentions):
            return None
        mentions.append((what, where))
    return Layout(text, mentions) if any(where != "missing" for _, where in mentions) else None


def parse_layout(text: str, models: list[LanguageModel]) -> Layout:
    """Which cup holds what, as mentioned: by word rules (read_layout), else by asking a language model. Raises
    RuntimeError if a model is needed and none answers."""
    if not text.strip():
        return Layout(text, [])
    if (layout := read_layout(text)) is not None:
        return layout
    whats = [*INGREDIENTS, "target"]
    schema = {"type": "object", "required": ["mentions"], "properties": {"mentions": {"type": "array", "items": {
        "type": "object", "required": ["what", "where"], "properties": {
            "what": {"type": "string", "enum": whats}, "where": {"type": "string", "enum": list(WHERE)}}}}}}
    examples = [(said, {"mentions": [{"what": w, "where": p} for w, p in m]}) for said, m in LAYOUT_EXAMPLES]
    answer, model = _ask(_chat(LAYOUT_SYSTEM, examples, text), schema, models, 200)
    mentions, seen = [], set()
    for m in answer.get("mentions", []):
        what, where = m.get("what"), m.get("where")
        if what in whats and where in WHERE and what not in seen:   # a repeat is the model talking to itself
            seen.add(what)
            mentions.append((what, where))
    return Layout(text, mentions, model)


def amounts(command: Command, menu: dict) -> dict[str, str]:
    """How much of each ingredient the order wants: the menu's drink, then the order's changes."""
    base = dict(menu.get(command.drink) or {})
    return {i: command.changes.get(i, base.get(i, "none")) for i in INGREDIENTS}


def plan_recipe(want: dict[str, str], cups: list[str], order: list[str]) -> Plan | str:
    """The pours to make, in the pouring order, and the cup to make the drink in; or, in words, why not.

    cups: what each cup on the table holds, left to right, as many as were seen (unknown where nobody said).
    The target cup is the one called "target"; if none is, the one cup nobody named."""
    named = [c for c in cups if c in INGREDIENTS]
    twice = sorted({c for c in named if named.count(c) > 1})
    if twice:
        return f"two cups were said to hold {' and '.join(twice)}"
    targets = [k for k, c in enumerate(cups) if c == "target"]
    left = [k for k, c in enumerate(cups) if c == "unknown"]
    if len(targets) > 1:
        return "more than one cup was called the target"
    if targets:
        target, guessed = targets[0], False
    elif len(left) == 1:
        target, guessed = left[0], True
    else:
        return ("every cup holds an ingredient, so there is no empty cup to make it in" if not left else
                f"{len(left)} cups were not named, so I do not know which one to make it in")
    pours = [(i, want[i], cups.index(i)) for i in order if want.get(i, "none") != "none" and i in cups]
    skipped = [i for i in order if want.get(i, "none") != "none" and i not in cups]
    if not pours:
        return "none of what goes in it is on the table" if skipped else "that drink has nothing in it"
    return Plan(pours, target, guessed, skipped)
