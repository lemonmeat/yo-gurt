"""Listen for the wake word ("Yo, gurt" / "yogurt") and print a line every time it fires. Run it on gurt:

    cd ~/yo-gurt && .venv/bin/python tools/wake_listen.py              # threshold saved with the model
    .venv/bin/python tools/wake_listen.py --threshold 0.8              # try a lower threshold
    .venv/bin/python tools/wake_listen.py --scores                     # also show the live score meter

It decides exactly as the app does in Idle (fsm.py): it scores the last 1.5 s of sound every 100 ms with
models/wake_word.onnx and fires after wake.frames windows in a row reach the threshold. The app may keep
running alongside it. Ctrl-C to stop.
"""

import argparse
import socket
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from yogurt import audio, config  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--machine", default="pi" if socket.gethostname() == "gurt" else "laptop",
                        help="which config/hardware_<machine>.yaml to use (default: pi on gurt, else laptop)")
    parser.add_argument("--threshold", type=float, help="score needed to fire (default: wake.threshold, else "
                        "the one saved with the model)")
    parser.add_argument("--frames", type=int, help="windows in a row above the threshold (default: wake.frames)")
    parser.add_argument("--scores", action="store_true", help="show the live score on one updating line")
    args = parser.parse_args()

    cfg = config.load(args.machine)
    model = config.path(cfg.models.wake_word)
    wake = audio.WakeWord(model, args.threshold if args.threshold is not None else cfg.wake.threshold)
    frames = args.frames or cfg.wake.frames
    mic = audio.Mic(cfg)
    mic.open()
    print(f"listening on '{cfg.mic.device}' with {model.name}: fires at {wake.threshold:.3f}, "
          f"{frames} windows in a row (Ctrl-C to stop)", flush=True)

    start, hits, count, quiet_until = time.monotonic(), 0, 0, 0.0
    try:
        while True:
            time.sleep(0.1)
            now = time.monotonic()
            if now - start < audio.WAKE_WINDOW_S:   # wait for the first full 1.5 s of sound
                continue
            p = wake.score(mic.audio(now - audio.WAKE_WINDOW_S))
            hits = hits + 1 if p >= wake.threshold else 0
            if args.scores:
                bar = "#" * int(p * 40)
                print(f"\r  score {p:.2f} |{bar:<40}|", end="", flush=True)
            if hits >= frames and now >= quiet_until:
                count += 1
                print(f"\r{time.strftime('%H:%M:%S')}  YOGURT #{count}  (score {p:.2f})" + " " * 40, flush=True)
                quiet_until = now + audio.WAKE_WINDOW_S   # one phrase, one line: it stays in the window this long
                hits = 0
    except KeyboardInterrupt:
        print(f"\nstopped: heard the wake word {count} time(s)")
    finally:
        mic.close()


if __name__ == "__main__":
    main()
