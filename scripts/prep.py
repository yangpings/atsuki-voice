"""Run GPT-SoVITS's four dataset steps for one speaker on one GPU, as the web UI's "1abc" button does.

    python scripts/prep.py --root C:/GPT-SoVITS --list voice/atsuki.list --wavs voice/raw --exp atsuki

Writes logs/<exp>/ inside GPT-SoVITS:
    2-name2text.txt     phonemes for each clip
    3-bert/             BERT features (Chinese only; empty for Japanese and English)
    4-cnhubert/         HuBERT features
    5-wav32k/           clips resampled to 32 kHz
    6-name2semantic.tsv semantic tokens for each clip
    7-sv_cn/            speaker fingerprints (v2Pro)
"""

import argparse
import os
import subprocess

from common import PRETRAINED, VERSION, gsv_env, gsv_python, gsv_root


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", help="GPT-SoVITS folder (or set GPT_SOVITS_ROOT)")
    ap.add_argument("--list", required=True)
    ap.add_argument("--wavs", required=True)
    ap.add_argument("--exp", required=True, help="experiment name, used for the output folders")
    a = ap.parse_args()

    root = gsv_root(a.root)
    opt = os.path.join(root, "logs", a.exp)
    os.makedirs(opt, exist_ok=True)
    env = gsv_env(
        root,
        inp_text=os.path.abspath(a.list),
        inp_wav_dir=os.path.abspath(a.wavs),
        exp_name=a.exp,
        opt_dir=opt,
        i_part="0",
        all_parts="1",
        bert_pretrained_dir=f"{PRETRAINED}/chinese-roberta-wwm-ext-large",
        cnhubert_base_dir=f"{PRETRAINED}/chinese-hubert-base",
        sv_path=f"{PRETRAINED}/sv/pretrained_eres2netv2w24s4ep4.ckpt",
        pretrained_s2G=f"{PRETRAINED}/v2Pro/s2Gv2Pro.pth",
        s2config_path=f"GPT_SoVITS/configs/s2{VERSION}.json",
    )

    def run(script: str) -> None:
        print("==", script, flush=True)
        subprocess.run([gsv_python(root), "-s", f"GPT_SoVITS/prepare_datasets/{script}"], cwd=root, env=env, check=True)

    run("1-get-text.py")
    os.replace(os.path.join(opt, "2-name2text-0.txt"), os.path.join(opt, "2-name2text.txt"))
    run("2-get-hubert-wav32k.py")
    run("2-get-sv.py")
    run("3-get-semantic.py")

    # The web UI merges the per-part files and adds this header; the trainers expect it.
    part = os.path.join(opt, "6-name2semantic-0.tsv")
    with open(part, encoding="utf-8") as f:
        rows = f.read().strip("\n").split("\n")
    with open(os.path.join(opt, "6-name2semantic.tsv"), "w", encoding="utf-8") as f:
        f.write("\n".join(["item_name\tsemantic_audio", *rows]) + "\n")
    os.remove(part)

    with open(os.path.join(opt, "2-name2text.txt"), encoding="utf-8") as f:
        texts = sum(1 for _ in f)
    print(f"prepared: {texts} texts, {len(rows)} semantic rows")


if __name__ == "__main__":
    main()
