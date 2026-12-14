# Yo-gurt

Say **"Yo, gurt, give me the yogurt"** and an SO-101 arm finds the yogurt cup, picks it up, and
holds it out to you, or to the person you pointed it at ("give *him* the yogurt").

Everything runs from one web page: live video with overlays that show what the robot sees and why
it is moving, the state machine, a Safe Stop and a Kill switch, buttons to step through states by
hand. Every dataset the models need is recorded and tidied up in the **Lab**
(<http://127.0.0.1:8080/lab>), modelled on Hugging Face's [LeLab](https://github.com/huggingface/leLab):
grasp demonstrations as timed recording sessions into LeRobot datasets (replay, inspect and delete
individual episodes), wrist-camera pictures (capture bursts, view, delete, relabel, draw the
detector's boxes) and wake-word clips (record, play, relabel, delete).

## Run it

```bash
uv sync                                    # Python 3.12+, installs everything the robot needs
echo 'OPENROUTER_API=<key>' > .env         # the language model that reads orders and what each cup holds (config slm)
uv run python -m piper_tts.download_voices en_US-lessac-medium --download-dir models/piper   # spoken replies
uv sync --extra train                      # only on the machine that trains/exports models
uv run python -m yogurt.train.detector pretrained   # writes the ready-made detector to models/

uv run yogurt laptop                       # uses config/hardware_laptop.yaml
uv run yogurt laptop --sim                 # same, with a simulated arm (no servos needed)
```

Open <http://127.0.0.1:8080> and log in with **gurt / gurt**.

The program starts in **Safe Stop**: the arm holds wherever it is and nothing moves until you click
**IDLE**. On macOS the terminal you launch from needs Camera and Microphone permission
(System Settings → Privacy & Security); without microphone permission the UI reports "pure silence".

## A demo has 3 minutes

A live demo gets **3 minutes in total**, from the order to the drink in someone's hand, so timing costs
have to be cut wherever they can be: every extra look, wait or slow move comes out of those 3 minutes.
Measure the cost of a step on the robot itself. For example, the cup detector takes about a second per
picture on the Pi's CPU, which is why Survey stops to look only every 30° (`cups.survey_step_deg`). See
`CLAUDE.md`.

## What each state does

| State | What happens | Model it uses | Until that model exists |
|---|---|---|---|
| **Idle** | Rests in the `idle` pose, listening for "Yo, gurt". | `wake_word.onnx` (you train it) | **Wake** button, or type a command |
| **Listen** | Records the command. Estimates who is speaking from the two microphones (time difference → bearing) and from mouth movement on each face; turns the arm to face them. No speech in 4 s → Idle. | YuNet face detector (bundled) | — |
| **Parse** | Speech → text → "is this a request for the robot?" Then Survey and Ask Cup Contents make sure every cup is known, and the language model plans the request from the world (cups by id and what each holds, people by face id): pours from cup to cup (little, medium, lots), then at most one cup handed to one person. The robot says the plan's reply. | Whisper (on the AI HAT+ 2 on the Pi), `google/gemini-2.5-flash-lite` on OpenRouter, Piper voice | type the command |
| **Survey** | Sweeps the wrist camera over `cups.survey_pan_deg` (-15° to +45°), finds every cup and matches each with the world view: a cup within `cups.survey_match_deg` of one seen before holds what that one held. Every cup known → plans the drink. | cup detector | **Cup here / Cups done** |
| **Ask Cup Contents** | Points the wrist camera at each cup it does not know and asks "What's in this cup?"; waits until it is told (asks again every `cups.ask_again_s`). The answer (an ingredient, empty = the cup the drink is made in, or something else) is kept for the next drinks. **Forget cups** clears it all. | `google/gemini-2.5-flash-lite` on OpenRouter | type the answer |
| **Check** | Raises the wrist camera, sweeps left → right until it sees a cup, then turns until the cup is centred. That is the pre-grasp pose. Nothing found → Idle. | `yogurt_detector.onnx` | **Yogurt centred** button |
| **Grasp** | `grasp.mode: scripted-cup`: from the grasp pose, turned `grasp.cup.pan_offset_deg` from where Check centred the cup, moves the jaw tips straight in at one height and one gripper angle until the bottom-right of the wrist picture is white (the cup is in the jaws); closes and lifts. `grasp.mode: act`: runs the ACT policy for `grasp.duration_s`. | scripted-cup: none. act: `models/act_grasp/` (you train it) | grasp by hand, **Grasp done** |
| **Verify** | Lifts the cup in front of the wrist camera and asks "is it held?". No → back to Check, for as long as it takes. | `grasp_verify.onnx` (you train it) | **Held / Not held** |
| **Handoff** | Turns to the target person, reaches out ("Here's your yogurt."), waits for a hand to take the cup (asks again halfway), lets go ("Enjoy!"). Nobody in `handoff.timeout_s` → says so and puts the cup back where the gripper closed on it. | `handoff_grab.onnx` (you train it) | **Taken** |
| **Return** | Back to the `idle` pose, then Idle. | — | — |
| **Safe Stop** | Freezes the arm; servos stay powered and hold. (Space bar) | — | — |
| **Kill** | Releases every servo and disconnects arm, cameras and microphone. (Esc) **Reconnect hardware** brings it back, in Safe Stop. | — | — |

Click any state in the top bar to jump straight to it. The wake word can only fire in Idle, so the
word "yogurt" inside a command can never re-trigger it.

## Spoken replies

After Parse the robot says what it understood, and in Handoff it tells the person to take the cup
([src/yogurt/talk.py](src/yogurt/talk.py)). The speech is made on the robot itself by
[Piper](https://github.com/OHF-Voice/piper1-gpl) (an ONNX voice, on the CPU; nothing goes online) and
played on the default sound output, or the one named by `talk.device` in the hardware file. Get the voice
once per machine:

```bash
uv run python -m piper_tts.download_voices en_US-lessac-medium --download-dir models/piper
```

That writes `models/piper/en_US-lessac-medium.onnx` and its `.onnx.json` (`models.voice` in the hardware
file; any other [Piper voice](https://huggingface.co/rhasspy/piper-voices) works; `-low` and `-x_low`
voices are quicker on the Pi). The lines are `talk.lines` in `config/robot.yaml`: which one is said is decided from
the language model's answer, so a reply never says anything the parse did not. Every line also goes in
the event log ("says …"), and if the voice is missing the robot works silently and the log shows what it
would have said. The "Models and hardware" panel shows the voice under "spoken replies".

While the robot talks, and for `talk.echo_s` after, the microphones ignore what they hear: its own
words cannot fire the wake word, count as a command or turn the arm towards the loudspeaker. Safe Stop,
Kill and the start of Listen cut it off mid-sentence. **Not yet heard on the robot.**

## First time with the real arm

Do these once, in Safe Stop, with a hand near the KILL button. They take about ten minutes and
replace guesses in the config with facts about your robot.

1. **Port.** `arm.port: auto` works when the follower is the only USB serial device. With the leader
   also plugged in, put both ports in `config/hardware_laptop.yaml` (`lerobot-find-port`).
2. **Calibration.** `config/arm_config.json` is the file from the brief. If the servos hold a different
   calibration, the program writes this one to them at connect (and says so in the terminal).
3. **Poses.** `config/poses.yaml` was computed from the SO-101 model, not tried on your arm. In the Arm
   panel press **Go there** for `idle`, `survey` and `handoff` one at a time and watch. To fix one:
   **Release servos**, move the arm by hand, **Engage servos**, **Save current as …**.
   - `survey`: wrist camera looking down at the table, gripper open and about 15 cm above the table.
     Check sweeps in this pose, and every grasp starts from it.
   - `handoff`: arm stretched out, gripper level so the cup stays upright (its gripper value is ignored).
4. **Directions.** Jog `shoulder_pan` with **+5**. If things in the *wrist* picture slide right instead
   of left, set `check.pan_sign: -1` in `config/robot.yaml`. Run a request and look at the top view: if the
   arm turns away from the person, fix `base_camera.pan_sign` / `base_camera.yaw_deg`.
5. **Microphones.** Measure the distance between the two microphone holes on the base camera and put it
   in `mic.spacing_m`. Speak from the left: if the pink "voice" line shows on the right, set `mic.flip: true`.
6. **Camera angles.** `hfov_deg` for both cameras are estimates; they only scale the bearings.
7. **Scripted cup grasp** (`grasp.cup` in `config/robot.yaml`). Teach the "grasp" pose (Teach / test), run
   Check, then Grasp, and watch the wrist video. If the jaws end up beside the cup, change `pan_offset_deg`;
   if they stop short or push the cup, change `white.bottom_right` / `white.whole`. `min_tip_m` keeps the jaw
   tips off the table.
8. **Base camera distance.** Carry measures how far out the target cup stands with the base camera only. In
   the Lab's Calibration tab, stand a cup at 4-6 measured distances, press Measure and save at each, then
   "Use this fit". Until it is calibrated, Carry stops before pouring.

## Safety

- Every motion goes through `Arm` ([src/yogurt/arm.py](src/yogurt/arm.py)): targets are clamped to the
  calibrated range minus 3°, the commanded position moves at a bounded speed (40°/s scripted, 150°/s
  ceiling for the policy and teleoperation), and it may lead the measured position by at most 15°, so a
  blocked arm is not pushed harder and harder. The ACT policy's output passes through the same limits.
- Servo temperatures are read every second and shown per joint; at 62 °C the servos are released.
- LeRobot's gripper protection (50 % torque, over-current limit) is applied at connect.
- If the serial link fails ten times in a row, or a move does not arrive, the robot stops and says why.
- Ctrl-C in the terminal does what Kill does. Kill lets the arm fall: support it if it is holding a cup.

## Data and training

Record everything in the **Lab** (the robot page's **Lab →** button), using the robot's own cameras and
microphones. Each Lab tab shows how much has been recorded, what is still missing, and the command
that trains its model. Each folder has its own instructions:

| What | Record | Guide | Train | Result |
|---|---|---|---|---|
| Wake word | Lab → Wake word | [data/wake_word](data/wake_word/README.md) | `uv run python -m yogurt.train.wake_word` | `models/wake_word.onnx` |
| Yogurt detector | Lab → Wrist images | [data/yogurt_detection](data/yogurt_detection/README.md) | `uv run python -m yogurt.train.detector train` | `models/yogurt_detector.onnx` |
| Grasp (ACT) | Lab → Grasp demonstrations | [data/grasp_act](data/grasp_act/README.md) | `lerobot-train …` (the Lab shows it) | `models/act_grasp/` |
| Grasp verification | Lab → Wrist images | [data/grasp_verify](data/grasp_verify/README.md) | `uv run python -m yogurt.train.classifier grasp_verify` | `models/grasp_verify.onnx` |
| Hand-off | Lab → Wrist images | [data/handoff_grab](data/handoff_grab/README.md) | `uv run python -m yogurt.train.classifier handoff_grab` | `models/handoff_grab.onnx` |

After training, press **Reload models** (in Safe Stop, on the robot page or in the Lab) or restart.
The "Models and hardware" panel shows which models are loaded.

The ready-made detector (`detector pretrained`) is COCO YOLO11s using its "cup" and "bowl" classes. It
found the yogurt in the brief's concept picture with a confidence between 0.3 and 0.7 depending on
framing, and it will also fire on mugs. Treat it as a way to get started and train your own.

## Raspberry Pi 5 + AI HAT+ 2

```bash
sudo apt install libportaudio2                # microphone and loudspeaker
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone <this repo> && cd yo-gurt && uv sync
echo 'OPENROUTER_API=<key>' > .env  # required: orders and cup contents are read on OpenRouter (config slm)
# copy models/ from the laptop, then:
uv run yogurt pi          # http://<pi-address>:8080 from the laptop, gurt / gurt
```

`config/hardware_pi.yaml` listens on the local network. The yogurt detector runs on the AI HAT+ 2
(Hailo-10H); every other model runs on the Pi's CPU. A path ending in `.hef` is run through HailoRT
([src/yogurt/infer.py](src/yogurt/infer.py), written from Hailo's reference `HailoInfer` example). If the
`.hef` is missing, or HailoRT cannot load it and run a test picture through it, the app loads
`models/yogurt_detector.onnx` instead and runs Check on the CPU; the "Models and hardware" panel says
"ready, on the CPU" and why. Put `models/yogurt_detector.onnx` in `hardware_pi.yaml` to always use the CPU.
**Nothing in this section has been run on a Pi or a HAT yet.**

**HailoRT on the Pi.** Raspberry Pi OS Trixie (64-bit), then:

```bash
sudo apt install dkms hailo-h10-all && sudo reboot   # not hailo-all: that is the original AI HAT+, and the two conflict
hailortcli fw-control identify                       # should say "Device Architecture: HAILO10H"
```

HailoRT's Python package (`hailort`, which provides `hailo_platform`) comes with `uv sync`: on Linux
aarch64 with Python 3.12 it is installed from [vendor/](vendor/), a wheel built on the robot's Pi from
[HailoRT 5.5.0](https://github.com/hailo-ai/hailort) (MIT, [vendor/LICENSE-hailort](vendor/LICENSE-hailort)).
It needs `libhailort.so.5.5.0` on the system (in `/usr/local/lib` on the robot, built from the same source);
a different HailoRT version needs a wheel built against it. To rebuild the wheel: configure and build the
HailoRT source with `-DHAILO_BUILD_PYBIND=1`, then run
`uv build --wheel --python .venv/bin/python` in `hailort/libhailort/bindings/python/platform`.

**Compiling the detector** needs a Linux x86_64 computer (not the Pi, not a Mac) with Hailo's Dataflow
Compiler **5.x** wheel, the one for Hailo-10H (Hailo-8 uses 3.x; their HEFs are not interchangeable),
from the [Hailo Developer Zone](https://hailo.ai/developer-zone/) (free account). On that computer, with
this repo, `data/yogurt_detection/` and `outputs/yogurt_detector/run/weights/best.pt` copied over:

```bash
uv sync --extra train
uv pip install hailo_dataflow_compiler-5.*.whl
uv run --no-sync python -m yogurt.train.detector hailo     # --weights outputs/yolo11s.pt for the ready-made one
```

That uses Ultralytics' Hailo export to calibrate the INT8 model on your wrist pictures and compile it,
with HailoRT's NMS on the chip, and writes `models/yogurt_detector.hef` and `.json` (the label names).
Copy both into `models/` on the Pi and press **Reload models**. The "Models and hardware" panel then shows
the detector as "ready, on the AI HAT+ 2". If the wheel will not install on this project's Python,
make a plain venv with the Python version the wheel supports, `pip install ultralytics` and the wheel
there, and run `yolo export model=best.pt format=hailo name=hailo10h imgsz=640 conf=0.1 data=<yaml>`,
where `<yaml>` lists the calibration pictures (the `hailo` mode writes one to
`outputs/yogurt_detector/calibration.yaml`).

- **Classifiers** could follow the same route (`format=hailo` supports classification models), but they
  are not YOLO models, so they would need Hailo's compiler directly. They are cheap on the CPU: leave them.
- The wake word and ACT policy stay on the CPU; speech-to-text runs on the HAT+ 2 (asr.hailo); the language
  model runs on OpenRouter. Hailo's own small language models (Llama3.2-1B and others) read 5 of 16 orders
  right in about 7 s a sentence (2026-12-13), against 16 of 16 in 0.5 s on OpenRouter: not used.

## Files

```
config/hardware_laptop.yaml, hardware_pi.yaml   ports, cameras, microphone, model files, web address
config/robot.yaml                               limits, timings, thresholds (same on every computer)
config/poses.yaml                               idle / survey / handoff, rewritten when you re-teach
config/arm_config.json                          follower calibration
data/                                           datasets + how to record each
models/                                         trained models (not in git)
src/yogurt/app.py        web server, login, video streams, API
src/yogurt/fsm.py        the state machine
src/yogurt/arm.py        the arm and its safety limits
src/yogurt/audio.py      microphone, voice direction, wake word, speech-to-text
src/yogurt/vision.py     faces and mouth movement, yogurt detector, classifiers
src/yogurt/parse.py      the language-model command parser
src/yogurt/talk.py       spoken replies (Piper text-to-speech)
src/yogurt/grasp.py      ACT policy runner, and the scripted cup grasp's white-picture test
src/yogurt/kinematics.py SO-101 forward/inverse kinematics (from the so101_new_calib URDF)
src/yogurt/collect.py    wake-word clips, wrist-image bursts and detector boxes: record, list, move, delete
src/yogurt/lab.py        grasp demonstration datasets: recording sessions, episode deletion
src/yogurt/static/       index.html (the robot page), lab.html (the Lab)
src/yogurt/overlay.py    what is drawn on the video
src/yogurt/infer.py      ONNX (CPU) / HEF (Hailo) model loading
src/yogurt/train/        the three training scripts
```

`uv run pytest` runs eight tests: joint limits, the motion limiter, voice direction, a full request
through the state machine followed by Safe Stop and Kill, the login, a whole Lab recording session
(re-record, time-out, pause, resume; only the takes you end are kept), browsing and deleting
episodes, and tidying up wake-word clips and wrist pictures (relabel, delete, boxes).
