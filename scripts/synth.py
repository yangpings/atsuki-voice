"""Speak test lines with a trained voice.

    python scripts/synth.py --root C:/GPT-SoVITS \
        --gpt C:/GPT-SoVITS/GPT_weights_v2Pro/atsuki-e15.ckpt \
        --sovits C:/GPT-SoVITS/SoVITS_weights_v2Pro/atsuki_e12_s360.pth \
        --ref voice/raw/atsuki_46.wav --ref-text "<what the reference clip says>" --ref-lang ja \
        --aux voice/raw/atsuki_35.wav --aux voice/raw/atsuki_18.wav \
        --lines examples/lines.txt --out samples

--lines is a text file of `lang|text`, one per line (lang: ja, en, all_zh, zh, ko, yue).
Output: <out>/01-ja.wav, 02-ja.wav, ...

Language branches. Instead of the reference and sampling flags, a branch file can hold one complete setup per
language (checkpoints, reference, split, pause, sampling, text fixes), so each language is tuned on its own:

    python scripts/synth.py --branches branches.json --branch en --lines examples/lines-en.txt --out samples

A branch is {"gpt": ..., "sovits": ..., "request": {...TTS.run fields...}, "en_destress": bool,
"en_abbreviations": bool, "zh_fixes": {"split_words": [...], "add_words": [...]}}. Its paths are relative to the
GPT-SoVITS folder (--root). With a branch, the lines file may hold plain text; the branch sets the language.
"""

import argparse
import json
import os
import sys

from common import PRETRAINED, VERSION, gsv_root, utf8_stdout


def main() -> None:
    utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--root")
    ap.add_argument("--branches", help="a JSON file of language branches (see above)")
    ap.add_argument("--branch", help="which branch in --branches to use")
    ap.add_argument("--gpt")
    ap.add_argument("--sovits")
    ap.add_argument("--ref", help="reference clip, 3 to 10 seconds")
    ap.add_argument("--ref-text", help="exactly what the reference clip says")
    ap.add_argument("--ref-lang", default="ja")
    ap.add_argument("--aux", action="append", default=[], help="extra clips that help the voice match (repeatable)")
    ap.add_argument("--lines", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--top-k", type=int, default=15)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--split", default="cut5", help="cut0 (none), cut1, cut2, cut3, cut4, cut5 (every punctuation), sent")
    ap.add_argument("--pause", type=float, default=0.3, help="seconds of silence added after each split fragment")
    a = ap.parse_args()

    root = gsv_root(a.root)
    out = os.path.abspath(a.out)
    branch = None
    if a.branch:
        if not a.branches:
            ap.error("--branch needs --branches")
        base = root  # branch paths are relative to the GPT-SoVITS folder, as in serve.py
        with open(a.branches, encoding="utf-8") as f:
            branch = json.load(f)[a.branch]
        rel = lambda p: p if os.path.isabs(p) else os.path.join(base, p)  # noqa: E731
        gpt, sovits = rel(branch["gpt"]), rel(branch["sovits"])
        branch["request"]["ref_audio_path"] = rel(branch["request"]["ref_audio_path"])
        branch["request"]["aux_ref_audio_paths"] = [rel(p) for p in branch["request"].get("aux_ref_audio_paths", [])]
    else:
        missing = [n for n in ("gpt", "sovits", "ref", "ref_text") if not getattr(a, n)]
        if missing:
            ap.error("without --branch, these are required: " + ", ".join("--" + n.replace("_", "-") for n in missing))
        # Every path is relative to where you run this, resolved before moving into the GPT-SoVITS folder.
        gpt, sovits, ref = (os.path.abspath(p) for p in (a.gpt, a.sovits, a.ref))
        aux = [os.path.abspath(p) for p in a.aux]
    with open(a.lines, encoding="utf-8") as f:
        lines = []
        for ln in f:
            ln = ln.strip()
            if ln and not ln.startswith("#"):
                lines.append(ln.split("|", 1) if "|" in ln[:8] else [None, ln])
    os.makedirs(out, exist_ok=True)

    # The pretrained paths in the config are relative to the GPT-SoVITS folder.
    os.chdir(root)
    sys.path[:0] = [root, os.path.join(root, "GPT_SoVITS")]
    import soundfile as sf
    from TTS_infer_pack.TTS import TTS, TTS_Config

    import frontends

    frontends.install()

    tts = TTS(
        TTS_Config(
            {
                "custom": {
                    "device": "cuda",
                    "is_half": True,
                    "version": VERSION,
                    "t2s_weights_path": gpt,
                    "vits_weights_path": sovits,
                    "bert_base_path": f"{PRETRAINED}/chinese-roberta-wwm-ext-large",
                    "cnhuhbert_base_path": f"{PRETRAINED}/chinese-hubert-base",  # sic: GPT-SoVITS spells it this way
                }
            }
        )
    )
    for i, (lang, text) in enumerate(lines, 1):
        if branch:
            req = {**branch["request"], "text": frontends.prepare(text, branch)}
            lang = req["text_lang"]
        else:
            frontends.prepare("", {})  # no fixes: GPT-SoVITS's own behaviour
            req = {
                "text": text,
                "text_lang": lang,
                "ref_audio_path": ref,
                "aux_ref_audio_paths": aux,
                "prompt_text": a.ref_text,
                "prompt_lang": a.ref_lang,
                "top_k": a.top_k,
                "top_p": 1,
                "temperature": a.temperature,
                "text_split_method": a.split,
                "fragment_interval": a.pause,
                "batch_size": 1,
                "speed_factor": a.speed,
                "seed": a.seed,
                "repetition_penalty": 1.35,
                "parallel_infer": True,
            }
        for sr, audio in tts.run(req):
            sf.write(os.path.join(out, f"{i:02d}-{lang.replace('all_', '')}.wav"), audio, sr)
        print(f"{i:02d} {lang} ok", flush=True)


if __name__ == "__main__":
    main()
