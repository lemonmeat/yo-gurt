"""Understand what people say, and plan what to do, with a language model on OpenRouter (config slm).

Every question goes to that one model and is answered in a fixed JSON shape (a strict schema): nothing is read by
word rules, and when OpenRouter cannot be reached (no key, offline, out of credit, past slm.timeout_s twice), the
robot says it did not understand.

parse_command        is what was said a request for the robot at all (Parse)? And a short reply to say back to it.
make_plan            the plan for a request, from the world (the cups by id, what the person said each holds, the
                     people in view by id): pours from one cup into another (little, medium, lots), in order, then
                     at most one cup handed to one person, last.

The answer to "What's in this cup?" is not read here: it is kept as said, and make_plan reads it.
"""

import json
import logging
import urllib.error
import urllib.request
from dataclasses import dataclass

from . import config

log = logging.getLogger(__name__)

AMOUNTS = ("little", "medium", "lots")   # how much one pour is; the seconds per amount are in config pour.seconds

ORDER_SYSTEM = """You read one sentence that a person said to a robot arm named Gurt. The robot makes drinks \
by pouring from one cup into another (coffee, milk, chocolate, sugar), and hands cups to people. The sentence comes \
from a speech recogniser, so it may contain small mistakes, and the robot's name ("Gurt", "Yo Gurt", "Yogurt", or \
misheard as "Yo girl", "Yo good") may appear at the start.

Reply with JSON: "request": "task" if the person asks the robot to make a drink, pour something, or give or \
bring a cup or drink to somebody. "nothing" for anything else: questions, greetings, thanks, small talk, unclear \
words, cancelling, or only the robot's name.
"reply": what the robot says back aloud, one short friendly sentence. For a task, that it will look at the cups \
first. For anything else, answer the person naturally, as Gurt would."""

ORDER_EXAMPLES = [("make me a latte", "task", "Sure, let me look at the cups."),
                  ("gurt, a mocha for him please", "task", "One mocha coming up, let me look at the cups."),
                  ("pour some milk into the coffee", "task", "Okay, let me find the milk and the coffee."),
                  ("hand me the empty cup", "task", "Sure, let me look at the cups."),
                  ("hi", "nothing", "Hi there! Want me to make you a drink?"),
                  ("what time is it", "nothing", "I don't have a clock, sorry, but I can make you a coffee."),
                  ("thank you", "nothing", "You're welcome!"), ("yo gurt", "nothing", "Yes? What can I make you?")]


@dataclass
class Command:
    text: str
    kind: str                   # "task" or "nothing"
    reply: str = ""             # what the robot says back
    model: str = ""             # the language model that answered ("": none was asked)


@dataclass
class Pour:
    source: str                 # cup id, e.g. "c2"
    into: str                   # cup id
    amount: str                 # AMOUNTS
    what: str                   # what is poured, in a word or two ("coffee"), to say and log


@dataclass
class Plan:
    pours: list[Pour]                    # in order
    present: tuple[str, str] | None      # (cup id, person id): handed over last; None: nothing is
    reply: str                           # what the robot says it will do


OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_KEYS = ("OPENROUTER_API", "OPENROUTER_API_KEY")   # the key's name in .env or the environment


@dataclass(frozen=True)
class LanguageModel:
    """The model on OpenRouter that answers every question (config slm)."""
    name: str           # an OpenRouter model id, e.g. "google/gemini-2.5-flash-lite"
    timeout_s: float = 5

    def ask(self, messages: list[dict], schema: dict) -> dict:
        """The JSON the model answers, in the schema. Blocking: call it from a worker thread. One retry, since a
        single slow or dropped request should not lose an order. Raises RuntimeError if it does not answer."""
        key = next((k for name in OPENROUTER_KEYS if (k := config.secret(name))), "")
        if not key:
            raise RuntimeError(f"no OpenRouter key: put {OPENROUTER_KEYS[0]}=<key> in .env")
        body = {"model": self.name, "messages": messages, "temperature": 0,
                "response_format": {"type": "json_schema",
                                    "json_schema": {"name": "answer", "strict": True, "schema": _strict(schema)}},
                "provider": {"require_parameters": True, "sort": "latency"}}
        request = urllib.request.Request(OPENROUTER_URL, json.dumps(body).encode(),
                                         {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
        for attempt in (1, 2):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                    text = json.loads(response.read())["choices"][0]["message"]["content"].strip()
                return json.loads(text.removeprefix("```json").removesuffix("```"))
            except urllib.error.HTTPError as e:   # 402: the key's credit is used up; no retry helps
                raise RuntimeError(f"OpenRouter said {e.code}: {e.read().decode(errors='replace')[:200]}") from e
            except Exception as e:
                if attempt == 2:
                    raise RuntimeError(f"OpenRouter did not answer ({e})") from e
                log.warning("OpenRouter did not answer (%s): asking again", e)


def language_model(slm: dict) -> LanguageModel:
    """The model config slm names."""
    return LanguageModel(slm["model"], slm.get("timeout_s", 5))


def _strict(schema):
    """OpenRouter's strict JSON schemas want every object closed."""
    if isinstance(schema, dict):
        closed = {k: _strict(v) for k, v in schema.items()}
        if closed.get("type") == "object":
            closed["additionalProperties"] = False
        return closed
    return [_strict(v) for v in schema] if isinstance(schema, list) else schema


def _chat(system: str, examples: list[tuple[str, dict]], text: str) -> list[dict]:
    messages = [{"role": "system", "content": system}]
    for said, answer in examples:
        messages += [{"role": "user", "content": said}, {"role": "assistant", "content": json.dumps(answer)}]
    return messages + [{"role": "user", "content": text}]


def parse_command(text: str, model: LanguageModel) -> Command:
    """Is this a request for the robot, and what does it say back? Raises RuntimeError if the model does not
    answer."""
    if not text.strip():
        return Command(text, "nothing")
    schema = {"type": "object", "required": ["request", "reply"],
              "properties": {"request": {"type": "string", "enum": ["task", "nothing"]}, "reply": {"type": "string"}}}
    examples = [(said, {"request": kind, "reply": reply}) for said, kind, reply in ORDER_EXAMPLES]
    answer = model.ask(_chat(ORDER_SYSTEM, examples, text), schema)
    return Command(text, answer["request"], answer["reply"], model.name)


PLAN_SYSTEM = """You plan what a robot arm does for a request someone made. The arm can do only two things:
- pour from one cup into another: "little", "medium" or "lots" of what the first cup holds;
- hand one cup to one person, as the very last thing.
You get the request, the cups on the table by id with what each holds (the person's own words for it, from a \
speech recogniser, so they may contain small mistakes; poured additions follow a "+"), the people in view by id (the speaker is \
the one who asked; "deg_from_speaker" is how far each other person stands from the speaker), and the menu: how \
much of each ingredient goes in each known drink.

Make a drink in an empty cup, one pour per ingredient, in the order coffee, chocolate, milk, sugar. Never pour \
from an empty cup, or from a cup into itself. Hand the drink over at the end to whoever it is for: the speaker \
("me", or nobody said), or another person ("him", "her", "my friend": the other person nearest the speaker; if \
nobody else is in view, the speaker). Pour an ingredient only from a cup that holds exactly that \
ingredient: never one ingredient in place of another. Leave out an ingredient no cup holds and say so in the reply.

Reply with JSON: "reply": one short friendly sentence the robot says about what it will do. "pours": the pours, \
in order, each with "what": the ingredient poured, in a word or two ("coffee"). "present_cup", "present_to": the cup handed over and to whom, or "" and "" if nothing is handed over. \
"problem": "" if it can be done; otherwise, in a few plain words for the person, why not (then no pours, nothing \
handed over)."""

PLAN_EXAMPLE = (
    {"request": "make her a latte with extra sugar", "speaker": "p1",
     "cups": [{"id": "c1", "holds": "milk"}, {"id": "c2", "holds": "that one's got the coffee in it"},
              {"id": "c3", "holds": "nothing, that's my cup"}, {"id": "c4", "holds": "sugar"}],
     "people": [{"id": "p1", "deg_from_speaker": 0}, {"id": "p2", "deg_from_speaker": 25}],
     "menu": {"latte": {"coffee": "little", "milk": "lots"}}},
    {"reply": "Okay, a latte with extra sugar for her.",
     "pours": [{"from": "c2", "into": "c3", "amount": "little", "what": "coffee"},
               {"from": "c1", "into": "c3", "amount": "lots", "what": "milk"},
               {"from": "c4", "into": "c3", "amount": "lots", "what": "sugar"}],
     "present_cup": "c3", "present_to": "p2", "problem": ""})


def make_plan(request: str, cups: dict[str, str], people: dict[str, float], speaker: str, menu: dict,
              model: LanguageModel) -> Plan | str:
    """The language model's plan for a request, as it gives it, or in words why it cannot be done. cups: id -> what
    the person said it holds; people: id -> degrees from the speaker. Raises RuntimeError if the model does not answer."""
    cup_ids, person_ids = list(cups), list(people)
    schema = {"type": "object", "required": ["reply", "pours", "present_cup", "present_to", "problem"], "properties": {
        "reply": {"type": "string"},
        "pours": {"type": "array", "items": {"type": "object", "required": ["from", "into", "amount", "what"], "properties": {
            "from": {"type": "string", "enum": cup_ids}, "into": {"type": "string", "enum": cup_ids},
            "amount": {"type": "string", "enum": list(AMOUNTS)}, "what": {"type": "string"}}}},
        "present_cup": {"type": "string", "enum": [*cup_ids, ""]},
        "present_to": {"type": "string", "enum": [*person_ids, ""]},
        "problem": {"type": "string"}}}
    world = {"request": request, "speaker": speaker,
             "cups": [{"id": k, "holds": what} for k, what in cups.items()],
             "people": [{"id": k, "deg_from_speaker": round(deg)} for k, deg in people.items()], "menu": menu}
    said, answer = PLAN_EXAMPLE
    examples = [(json.dumps(said), answer)]
    a = model.ask(_chat(PLAN_SYSTEM, examples, json.dumps(world)), schema)
    if a["problem"]:
        return a["problem"]
    present = (a["present_cup"], a["present_to"]) if a["present_cup"] else None
    return Plan([Pour(p["from"], p["into"], p["amount"], p["what"]) for p in a["pours"]], present, a["reply"])
