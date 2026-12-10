"""The Claude grasp's pilot. Run it on the laptop while the robot grasps with grasp.mode: claude:

    python3 tools/claude_pilot.py                 # robot at http://10.9.87.2:8080 (user/password gurt)
    python3 tools/claude_pilot.py --url http://<pi>:8080 --model claude-sonnet-5-5 --effort medium

Every step it fetches what the robot sees (/api/pilot/observation: the joints and their limits, the kinematics, the
wrist and base pictures), hands it to Claude, and sends Claude's answer, the joints to go to next, back to the
robot (/api/pilot/action). One Claude conversation per grasp attempt, kept whole: every step's message and every
answer stay in it. Claude runs through Claude Code (`claude -p`, your Claude plan: no API key), as one long-lived
process per attempt, with no tools and none of Claude Code's own instructions: only SYSTEM_PROMPT below.
Standard library only. Leave it running: it waits for the next attempt by itself. Ctrl-C to stop.
"""

import argparse
import base64
import json
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
WORKDIR = Path.home() / ".cache" / "claude_pilot"   # empty on purpose: no project's CLAUDE.md or memory is read

SCHEMA = {
    "type": "object",
    "properties": {**{j: {"type": "number"} for j in JOINTS}, "done": {"type": "boolean"}},
    "required": [*JOINTS, "done"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = """# LeRobot Arm Policy

You are tele-operating an instance of the LeRobot SO-101, outfitted with a wrist camera. Your goal is to pick up the \
yellow cube. The yellow cube is 2.4cm wide. You are outputting JSON of the new servo values that the robot should \
move to, and then you will be passed a new image from the wrist camera. The servos will smoothly transition between \
states, and outputs will be monitored by a human – no need to be particularly careful.

## Approximate link lengths

Joint    Length
shoulder_pan    60 mm
shoulder_lift (upper arm)    125 mm
elbow_flex (forearm)    125 mm
wrist_flex    60 mm
wrist_roll    30 mm
gripper    40 mm

## What the numbers mean

- Joint values are in degrees. 0° is the middle of each joint's calibrated range, not a "home" pose: with every \
joint at 0° the arm points straight out forward, horizontal, the gripper about 39 cm out and 23 cm up.
- Directions (each message also gives the exact effect of +5° on each joint at the current pose - use it):
  - shoulder_pan turns the whole arm about the vertical axis; positive turns it to the right (towards -y).
  - shoulder_lift: positive swings the upper arm forward and down.
  - elbow_flex: positive bends the forearm down.
  - wrist_flex: positive tips the gripper further down.
  - wrist_roll turns the gripper (and the wrist camera, so the picture rotates) about its pointing direction; \
around -90° is its usual angle, where the jaws open sideways.
  - pitch, how far the gripper points below horizontal, is shoulder_lift + elbow_flex + wrist_flex.
- gripper is 0 to 100: 0 fully closed, 100 fully open (percent). A closed empty gripper reads about 1; closed on \
the cube it stops at about 5-17. Open it wide (about 90) on the way in; command 0 to squeeze the cube.
- The kinematics in each message are worked out from the joints with the SO-101's URDF. Positions are of the \
gripper point, between the jaw tips, in centimetres from the base: x forward, y to the left, z up. reach and height \
are the same point in the vertical plane the arm points along.
- The table is about {table_cm:.1f} cm up in that frame: keep the jaw tips at or above about {min_cm:.1f} cm (z), \
or they press on the table.
- Every value you send is limited to its joint's range (given with the state). The arm moves to it at about \
{speed} degrees per second, waits for it to settle, and only then are new pictures taken. A move that ends a little \
short (sagging under its own weight, or blocked) is normal: the next state shows where it really got to.

## The cameras

- The wrist camera is on the gripper, looking along the jaws ({wrist_hfov}° wide). The jaws are at the bottom of \
its picture. When the open jaws are around the cube (gripper about {target_pitch:.0f}° down), the cube appears at \
about {tx:.0%} across and {ty:.0%} down the picture, its box about {tsize:.0%} of the picture's height tall. With \
the wrist at its usual roll, a cube right of centre needs a {pan_dir} shoulder_pan.
- The base camera is on the arm's base and turns with shoulder_pan, looking out the way the arm points \
({base_hfov}° wide). It shows the arm and the table from behind: use it to judge distance and height.

## Answering

Reply with nothing but the JSON: all six joints, and "done". Set "done" to true only once the cube is held in the \
closed gripper and lifted clear of the table (the arm first goes to the joints in that same answer). Your earlier \
answers stay in this conversation, so you can compare what you asked for with where the joints actually went."""


class Robot:
    def __init__(self, url: str, user: str, password: str):
        self.url = url.rstrip("/")
        self.auth = "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode()

    def _call(self, path: str, body: dict | None = None, timeout: float = 30):
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(self.url + path, data=data, headers={
            "Authorization": self.auth, "Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return None if response.status == 204 else json.loads(response.read())

    def observation(self, after: str) -> dict | None:
        """The next step to answer, or None if there was none for 20 s."""
        return self._call(f"/api/pilot/observation?after={urllib.parse.quote(after)}")

    def act(self, observation: dict, answer: dict) -> None:
        self._call("/api/pilot/action", {"attempt": observation["attempt"], "step": observation["step"],
                                          "joints": {j: answer[j] for j in JOINTS}, "done": answer["done"]})


class Claude:
    """One conversation: a long-lived `claude -p` taking stream-json messages, answering in SCHEMA."""

    def __init__(self, system: str, model: str, effort: str):
        WORKDIR.mkdir(parents=True, exist_ok=True)
        self.process = subprocess.Popen(
            ["claude", "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
             "--model", model, "--effort", effort, "--tools", "", "--strict-mcp-config", "--disable-slash-commands",
             "--system-prompt", system, "--json-schema", json.dumps(SCHEMA), "--no-session-persistence"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=WORKDIR)

    def ask(self, content: list) -> dict:
        """Send one user message (text and image blocks); Claude's answer as a dict."""
        self.process.stdin.write(json.dumps({"type": "user", "message": {"role": "user", "content": content}}) + "\n")
        self.process.stdin.flush()
        for line in self.process.stdout:
            message = json.loads(line)
            if message.get("type") != "result":
                continue
            if message.get("is_error"):
                raise RuntimeError(f"Claude: {message.get('result') or message.get('subtype')}")
            answer = message.get("structured_output") or json.loads(message["result"])
            missing = [k for k in SCHEMA["required"] if k not in answer]
            if missing:
                raise RuntimeError(f"Claude's answer has no {', '.join(missing)}: {answer}")
            return answer
        raise RuntimeError(f"Claude stopped: {self.process.stderr.read().strip()[-500:]}")

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.stdin.close()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()


def system_prompt(context: dict) -> str:
    target = context["cube_between_jaws"]
    return SYSTEM_PROMPT.format(
        table_cm=context["min_jaw_height_cm"] - 2.0, min_cm=context["min_jaw_height_cm"], speed=context["speed_dps"],
        wrist_hfov=context["wrist_hfov_deg"], base_hfov=context["base_hfov_deg"],
        target_pitch=context["cube_between_jaws_pitch_deg"], tx=target["x"], ty=target["y"], tsize=target["size"],
        pan_dir="larger" if context["wrist_pan_sign"] > 0 else "smaller")


def state_message(observation: dict) -> list:
    """The user message for one step: the state (as the plan has it), the kinematics, then both pictures."""
    joints, limits, k = observation["joints"], observation["limits"], observation["kinematics"]
    rows = [f'    "{j}": {joints[j]},  # max: {limits[j][1]}, min: {limits[j][0]}' for j in JOINTS]
    g = k["gripper_cm"]
    moves = [f"  {j}: x {d['x_cm']:+.2f}, y {d['y_cm']:+.2f}, z {d['z_cm']:+.2f} cm, pitch {d['pitch_deg']:+.1f}°"
             for j, d in k["per_plus_5_deg"].items()]
    text = "\n".join([
        f"Step {observation['step']}.",
        "Current state -> {", *rows, "}",
        "",
        f"Kinematics: the gripper point is at x {g['x']} cm, y {g['y']} cm, z {g['z']} cm (reach {k['reach_cm']} cm, "
        f"height {k['height_cm']} cm), pointing {k['pitch_deg']}° below horizontal.",
        "+5° on each joint, from here, would move it by:", *moves,
        "  wrist_roll: turns the gripper and the wrist picture about the pointing direction (no move).",
    ])
    content = [{"type": "text", "text": text}]
    for name in ("wrist", "base"):
        picture = observation.get(f"{name}_jpeg")
        if picture:
            content += [{"type": "text", "text": f"{name.capitalize()} camera:"},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": picture}}]
        else:
            content += [{"type": "text", "text": f"({name} camera: no picture)"}]
    return content


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://10.9.87.2:8080")
    parser.add_argument("--user", default="gurt")
    parser.add_argument("--password", default="gurt")
    parser.add_argument("--model", default="claude-sonnet-5-5")
    parser.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    args = parser.parse_args()

    robot, claude, attempt, answered = Robot(args.url, args.user, args.password), None, None, ""
    print(f"pilot: waiting for a Claude grasp on {args.url} (pick 'Claude, from the laptop' as the grasp model)")
    try:
        while True:
            try:
                observation = robot.observation(answered)
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                print(f"pilot: robot not reachable ({e}) - retrying")
                time.sleep(2)
                continue
            if observation is None:
                continue
            if observation["attempt"] != attempt:   # a new grasp attempt: a new conversation
                if claude is not None:
                    claude.close()
                attempt = observation["attempt"]
                claude = Claude(system_prompt(observation["context"]), args.model, args.effort)
                print(f"\n=== attempt {attempt} ===")
            started = time.monotonic()
            answer = claude.ask(state_message(observation))
            print(f"step {observation['step']} ({time.monotonic() - started:.1f} s): "
                  + json.dumps({j: answer[j] for j in [*JOINTS, "done"]}))
            try:
                robot.act(observation, answer)
            except urllib.error.HTTPError as e:   # the step ended meanwhile (Grasp done, Safe Stop...)
                print(f"pilot: the robot did not take it: {e.read().decode(errors='replace')}")
            answered = f"{observation['attempt']}/{observation['step']}"
    except KeyboardInterrupt:
        print("\npilot: stopped")
    except RuntimeError as e:
        sys.exit(f"pilot: {e}")
    finally:
        if claude is not None:
            claude.close()


if __name__ == "__main__":
    main()
