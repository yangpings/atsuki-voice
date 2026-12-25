"""Fine-tune both halves of GPT-SoVITS v2Pro for one speaker, with the settings the web UI would pass.

    python scripts/train.py --root C:/GPT-SoVITS --exp atsuki            # both
    python scripts/train.py --root C:/GPT-SoVITS --exp atsuki sovits     # one half

Run it with GPT-SoVITS's own Python (it needs PyYAML). Weights land in
SoVITS_weights_v2Pro/<exp>_e<N>_s<step>.pth and GPT_weights_v2Pro/<exp>-e<N>.ckpt.
"""

import argparse
import json
import os
import subprocess

import yaml

from common import PRETRAINED, VERSION, gsv_env, gsv_python, gsv_root


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("which", nargs="*", choices=["sovits", "gpt"], default=["sovits", "gpt"])
    ap.add_argument("--root")
    ap.add_argument("--exp", required=True)
    ap.add_argument("--batch", type=int, default=4, help="4 fits in 8 GB of VRAM")
    ap.add_argument("--sovits-epochs", type=int, default=12)
    ap.add_argument("--sovits-save-every", type=int, default=4)
    ap.add_argument("--gpt-epochs", type=int, default=15)
    ap.add_argument("--gpt-save-every", type=int, default=5)
    a = ap.parse_args()

    root = gsv_root(a.root)
    py = gsv_python(root)
    env = gsv_env(root, hz="25hz")
    s_dir = f"logs/{a.exp}"
    tmp = os.path.join(root, "TEMP")
    os.makedirs(tmp, exist_ok=True)

    if "sovits" in a.which:
        with open(os.path.join(root, f"GPT_SoVITS/configs/s2{VERSION}.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        os.makedirs(os.path.join(root, s_dir, f"logs_s2_{VERSION}"), exist_ok=True)
        # s2_train.py does not create the weights folder and silently skips saving without it.
        os.makedirs(os.path.join(root, f"SoVITS_weights_{VERSION}"), exist_ok=True)
        cfg["train"].update(
            batch_size=a.batch,
            epochs=a.sovits_epochs,
            text_low_lr_rate=0.4,
            pretrained_s2G=f"{PRETRAINED}/v2Pro/s2Gv2Pro.pth",
            pretrained_s2D=f"{PRETRAINED}/v2Pro/s2Dv2Pro.pth",
            if_save_latest=True,
            if_save_every_weights=True,
            save_every_epoch=a.sovits_save_every,
            gpu_numbers="0",
            grad_ckpt=False,
            lora_rank=32,
        )
        cfg["model"]["version"] = VERSION
        cfg["data"]["exp_dir"] = cfg["s2_ckpt_dir"] = s_dir
        cfg["save_weight_dir"] = f"SoVITS_weights_{VERSION}"
        cfg["name"] = a.exp
        cfg["version"] = VERSION
        path = os.path.join(tmp, "tmp_s2.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(cfg, f)
        print("== SoVITS", flush=True)
        subprocess.run([py, "-s", "GPT_SoVITS/s2_train.py", "--config", path], cwd=root, env=env, check=True)

    if "gpt" in a.which:
        with open(os.path.join(root, "GPT_SoVITS/configs/s1longer-v2.yaml"), encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        os.makedirs(os.path.join(root, s_dir, "logs_s1"), exist_ok=True)
        os.makedirs(os.path.join(root, f"GPT_weights_{VERSION}"), exist_ok=True)
        cfg["train"].update(
            batch_size=a.batch,
            epochs=a.gpt_epochs,
            save_every_n_epoch=a.gpt_save_every,
            if_save_every_weights=True,
            if_save_latest=True,
            if_dpo=False,
            half_weights_save_dir=f"GPT_weights_{VERSION}",
            exp_name=a.exp,
        )
        cfg["pretrained_s1"] = f"{PRETRAINED}/s1v3.ckpt"
        cfg["train_semantic_path"] = f"{s_dir}/6-name2semantic.tsv"
        cfg["train_phoneme_path"] = f"{s_dir}/2-name2text.txt"
        cfg["output_dir"] = f"{s_dir}/logs_s1_{VERSION}"
        path = os.path.join(tmp, "tmp_s1.yaml")
        with open(path, "w", encoding="utf-8") as f:
            f.write(yaml.dump(cfg, default_flow_style=False))
        print("== GPT", flush=True)
        subprocess.run([py, "-s", "GPT_SoVITS/s1_train.py", "--config_file", path], cwd=root, env=env, check=True)

    print("trained")


if __name__ == "__main__":
    main()
