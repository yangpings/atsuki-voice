"""Copy the source clips into one folder as <speaker>_NN.wav.

Takes a folder or a .zip. --match keeps only files whose name contains that text
(for example one language out of a multi-language set).

    python scripts/collect_clips.py "D:/clips.zip" voice/raw --speaker atsuki --match Japanese
"""

import argparse
import os
import shutil
import zipfile


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", help="a folder or a .zip of .wav files")
    ap.add_argument("out", help="folder to write the renamed clips to")
    ap.add_argument("--speaker", default="speaker")
    ap.add_argument("--match", default="", help="keep only names containing this text")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    def wanted(name: str) -> bool:
        base = name.rsplit("/", 1)[-1]
        return base.lower().endswith(".wav") and a.match in base

    n = 0
    if zipfile.is_zipfile(a.source):
        with zipfile.ZipFile(a.source) as z:
            for info in sorted((i for i in z.infolist() if not i.is_dir() and wanted(i.filename)), key=lambda i: i.filename):
                n += 1
                with open(os.path.join(a.out, f"{a.speaker}_{n:02d}.wav"), "wb") as f:
                    f.write(z.read(info))
    else:
        for root, _, files in os.walk(a.source):
            for name in sorted(f for f in files if wanted(f)):
                n += 1
                shutil.copyfile(os.path.join(root, name), os.path.join(a.out, f"{a.speaker}_{n:02d}.wav"))
    print(n, "clips")


if __name__ == "__main__":
    main()
