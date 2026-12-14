"""What the robot says aloud: short replies, so people know what it understood and when to take the cup.

Talker     Piper text-to-speech (an ONNX voice, run on the CPU) played on the speaker. A line is spoken in a thread
           of its own, so no state waits for it; a newer line replaces one still waiting, and the one playing is
           finished first. While the robot talks, the microphones ignore what they hear (Mic.ignore): its own
           words must not wake it, count as a command, or pull the arm towards the loudspeaker.
addressed  turns the command's words for who gets the yogurt round, to say them back: "my sister" -> "your sister".

The lines themselves are in config/robot.yaml (talk.lines); the state machine picks one (Brain.talk).
"""

import logging
import threading
import time

import numpy as np

from . import config
from .audio import find_mic

log = logging.getLogger("yogurt.talk")

TURNED = {"i": "you", "me": "you", "my": "your", "mine": "yours", "myself": "yourself",
          "we": "you", "us": "you", "our": "your", "ours": "yours", "ourselves": "yourselves"}


def addressed(words: str) -> str:
    """The recipient words of a command as the robot says them back to the person who spoke."""
    return " ".join(TURNED.get(word.lower(), word) for word in words.split())


class Talker:
    def __init__(self, cfg, mic):
        self.cfg, self.mic = cfg.talk, mic
        self.model_name = cfg.models.get("voice")
        self.piper = None
        self.error: str | None = "loading…"   # why nothing can be said; None once the voice is loaded
        self.problem: str | None = None       # why the last line could not be played, if it could not
        self.speaking: str | None = None      # the line playing now
        self._next: str | None = None         # the line waiting to be said
        self._wake = threading.Condition()
        self._cancel = threading.Event()
        self._cache: dict[str, tuple[np.ndarray, int]] = {}
        threading.Thread(target=self._run, name="talk", daemon=True).start()

    @property
    def status(self) -> str:
        if self.error:
            return self.error
        where = f" on '{self.cfg.device}'" if self.cfg.get("device") is not None else ""
        if self.problem:
            return f"error: {self.problem}"
        return f"ready ({config.path(self.model_name).stem}{where})" + \
            (f", saying “{self.speaking}”" if self.speaking else "")

    def speak(self, text: str) -> None:
        """Say this soon; returns at once. Nothing happens while there is no voice (status says why)."""
        if text:
            with self._wake:
                self._next = text
                self._wake.notify()

    @property
    def busy(self) -> bool:
        """A line is waiting, being made or playing."""
        return self._next is not None or self.speaking is not None

    def stop(self) -> None:
        """Hush: forget the waiting line and cut the playing one short (Safe Stop, Kill, the robot starts listening)."""
        with self._wake:
            self._next = None
        self._cancel.set()

    # ---- the talking thread -----------------------------------------------------------------

    def _run(self) -> None:
        self._load()
        while True:
            with self._wake:
                while self._next is None:
                    self._wake.wait()
                text, self._next = self._next, None
                self._cancel.clear()
            if self.piper is None:
                continue
            self.speaking = text
            try:
                self._play(*self._synthesize(text))
                self.problem = None
            except Exception as e:
                log.exception("saying %r", text)
                self.problem = f"could not say “{text}”: {e}"
            finally:
                self.speaking = None

    def _load(self) -> None:
        if not self.cfg.enabled:
            self.error = "not configured: talk.enabled is false"
            return
        file = config.path(self.model_name) if self.model_name else None
        if file is None or not file.exists():
            self.error = f"missing ({self.model_name or 'models.voice not set'}): see README, “Spoken replies”"
            return
        try:
            from piper_tts import PiperVoice

            self.piper = PiperVoice.load(file)
            self.error = None
        except Exception as e:
            log.exception("loading the voice %s", file)
            self.error = f"error: could not load the voice {file.name}: {e}"
            return
        log.info("voice '%s' ready", file.stem)
        for line in self.cfg.lines.values():   # the fixed lines now, so the first reply comes without a pause
            if "{" not in line:
                self._synthesize(line)

    def _synthesize(self, text: str) -> tuple[np.ndarray, int]:
        """The line as float32 mono samples, and their sample rate."""
        if text in self._cache:
            return self._cache[text]
        from piper_tts import SynthesisConfig

        style = SynthesisConfig(length_scale=self.cfg.length_scale, volume=self.cfg.volume)
        chunks = list(self.piper.synthesize(text, style))   # one per sentence
        sound = np.concatenate([c.audio_float_array for c in chunks]).astype(np.float32) if chunks \
            else np.zeros(0, np.float32)
        rate = chunks[0].sample_rate if chunks else self.piper.config.sample_rate
        if len(self._cache) < 64:   # the fixed lines, and the few recipients people say
            self._cache[text] = (sound, rate)
        return sound, rate

    def _play(self, sound: np.ndarray, rate: int) -> None:
        import sounddevice as sd

        device = self.cfg.get("device")
        if device is not None:
            device = find_mic(device, "output")
        info = sd.query_devices(device, "output")
        out_rate, channels = int(info["default_samplerate"]), min(2, int(info["max_output_channels"]))
        if out_rate != rate:   # many devices (ALSA ones on the Pi) take only their own rate; linear is fine for speech
            at = np.arange(int(len(sound) * out_rate / rate)) * (rate / out_rate)
            sound = np.interp(at, np.arange(len(sound)), sound).astype(np.float32)
        frames = np.repeat(sound[:, None], channels, axis=1)
        block = out_rate // 10   # write 0.1 s at a time, so stop() takes effect quickly
        with sd.OutputStream(device=device, samplerate=out_rate, channels=channels, dtype="float32") as stream:
            self.mic.ignore(time.monotonic() + stream.latency + len(frames) / out_rate + self.cfg.echo_s)
            for start in range(0, len(frames), block):
                if self._cancel.is_set():
                    stream.abort()
                    break
                stream.write(frames[start:start + block])
        self.mic.ignore(time.monotonic() + self.cfg.echo_s)   # the room's echo of the last word, then listen again
