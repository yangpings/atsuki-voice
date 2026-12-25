"""A speech worker for an app: keeps one GPT-SoVITS model loaded and speaks requests on stdin.

    <GPT-SoVITS>/.venv/Scripts/python.exe scripts/serve.py --root <GPT-SoVITS> --branches <branches.json>

Protocol, one JSON object per line:
    out  {"ready": true, "langs": ["en", "ja", "zh"]}                 once, when the model is loaded
    in   {"id": 1, "lang": "en", "text": "Good morning."}
    out  {"id": 1, "ok": true, "rate": 32000, "pcm": "<base64 int16 mono>"}
    out  {"id": 1, "ok": false, "error": "..."}
The worker exits when stdin closes, so it never outlives the app that started it. GPT-SoVITS's own
printing goes to stderr; stdout carries only the protocol.

Each language is a branch in the branch file (see synth.py): its own checkpoints, reference, split, pause,
sampling and text fixes. Paths in it are relative to --root.
"""

import argparse
import base64
import json
import os
import sys
import traceback


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="GPT-SoVITS folder")
    ap.add_argument("--branches", required=True)
    a = ap.parse_args()

    sys.stdin.reconfigure(encoding="utf-8")  # Windows would read the pipe in its local code page
    # Keep stdout for the protocol only: everything else (Python and C prints) goes to stderr.
    proto = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    root = os.path.abspath(a.root)
    with open(a.branches, encoding="utf-8") as f:
        branches = {k: v for k, v in json.load(f).items() if not k.startswith("_")}
    os.chdir(root)
    sys.path[:0] = [root, os.path.join(root, "GPT_SoVITS"), os.path.dirname(os.path.abspath(__file__))]

    import numpy as np
    from TTS_infer_pack.TTS import TTS, TTS_Config

    import frontends
    from common import PRETRAINED, VERSION

    class NoSaveConfig(TTS_Config):
        def save_configs(self, configs_path=None):  # don't rewrite GPT-SoVITS's tts_infer.yaml
            pass

    import torch

    gpu = torch.cuda.is_available()  # no NVIDIA card: the processor, slowly, in full precision
    first = next(iter(branches.values()))
    tts = TTS(
        NoSaveConfig(
            {
                "custom": {
                    "device": "cuda" if gpu else "cpu",
                    "is_half": gpu,
                    "version": VERSION,
                    "t2s_weights_path": first["gpt"],
                    "vits_weights_path": first["sovits"],
                    "bert_base_path": f"{PRETRAINED}/chinese-roberta-wwm-ext-large",
                    "cnhuhbert_base_path": f"{PRETRAINED}/chinese-hubert-base",
                }
            }
        )
    )
    frontends.install()
    print(json.dumps({"ready": True, "langs": sorted(branches)}), file=proto)

    for line in sys.stdin:
        if not line.strip():
            continue
        rid = None
        try:
            job = json.loads(line)
            rid, branch = job.get("id"), branches[job["lang"]]
            if branch["gpt"] != tts.configs.t2s_weights_path:
                tts.init_t2s_weights(branch["gpt"])
            if branch["sovits"] != tts.configs.vits_weights_path:
                tts.init_vits_weights(branch["sovits"])
                tts.prompt_cache["ref_audio_path"] = None  # prompt tokens come from this SoVITS; re-extract
            req = {**branch["request"], "text": frontends.prepare(job["text"], branch)}
            chunks = list(tts.run(req))
            rate = int(chunks[0][0])
            pcm = np.concatenate([c[1] for c in chunks]).astype(np.int16)
            out = {"id": rid, "ok": True, "rate": rate, "pcm": base64.b64encode(pcm.tobytes()).decode("ascii")}
        except Exception as error:  # report and keep serving
            traceback.print_exc()
            out = {"id": rid, "ok": False, "error": f"{type(error).__name__}: {error}"}
        print(json.dumps(out), file=proto)


if __name__ == "__main__":
    main()
