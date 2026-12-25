"""Draft the training list with Whisper: one `path|speaker|LANG|text` line per clip.

Read the list afterwards and fix or delete any line Whisper got wrong.

    python scripts/transcribe.py voice/raw voice/atsuki.list --speaker atsuki --lang ja --models whisper-models
"""

import argparse
import glob
import os

from common import utf8_stdout


def main() -> None:
    utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("wavs")
    ap.add_argument("out")
    ap.add_argument("--speaker", default="speaker")
    ap.add_argument("--lang", default="ja", help="Whisper language code: ja, en, zh, ko, yue")
    ap.add_argument("--models", default=None, help="where to keep the Whisper model (about 3 GB)")
    a = ap.parse_args()

    from faster_whisper import WhisperModel

    model = WhisperModel("large-v3", device="cuda", compute_type="float16", download_root=a.models)
    lines = []
    for path in sorted(glob.glob(os.path.join(a.wavs, "*.wav"))):
        segs, _ = model.transcribe(path, language=a.lang, beam_size=5, vad_filter=False, condition_on_previous_text=False)
        text = "".join(s.text for s in segs).strip()
        print(os.path.basename(path), text or "(nothing heard, skipped)")
        if text:
            lines.append(f"{os.path.abspath(path)}|{a.speaker}|{a.lang.upper()}|{text}")
    with open(a.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(len(lines), "lines")


if __name__ == "__main__":
    main()
