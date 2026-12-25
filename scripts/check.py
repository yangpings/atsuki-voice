"""Round-trip check: Whisper listens to each sample and prints what it heard.

If Whisper hears the line you asked for, the voice is saying it clearly. It does not judge
how much the voice sounds like the speaker; only your ears can.

    python scripts/check.py samples --models whisper-models
"""

import argparse
import glob
import os

from common import utf8_stdout


def main() -> None:
    utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", help="folder of NN-<lang>.wav files from synth.py")
    ap.add_argument("--models", default=None)
    a = ap.parse_args()

    import soundfile as sf
    from faster_whisper import WhisperModel

    model = WhisperModel("large-v3", device="cuda", compute_type="float16", download_root=a.models)
    for path in sorted(glob.glob(os.path.join(a.dir, "*.wav"))):
        lang = os.path.splitext(path)[0].rsplit("-", 1)[-1]
        segs, _ = model.transcribe(path, language=lang, beam_size=5)
        heard = "".join(s.text for s in segs).strip()
        print(f"{os.path.basename(path)} {sf.info(path).duration:.1f}s | {heard}")


if __name__ == "__main__":
    main()
