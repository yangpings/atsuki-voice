# Setting up GPT-SoVITS on Windows

This is the install that worked on Windows 11 with an RTX 3070 Ti Laptop GPU (8 GB), driver 560.94, using [uv](https://docs.astral.sh/uv/). It was tested against GPT-SoVITS commit `6d51ffc`. Newer commits may have fixed some of these problems, or moved them.

Plan for about 25 GB of disk:

| Part | Size |
|---|---|
| Python packages (PyTorch with CUDA is most of it) | About 10 GB |
| Pretrained models | About 6 GB |
| Whisper large-v3 | About 3 GB |
| The downloaded zips, which you can delete once unpacked | About 5.5 GB |

## 1. Get the code and a Python 3.11 environment

```powershell
git clone https://github.com/RVC-Boss/GPT-SoVITS
cd GPT-SoVITS
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe torch torchaudio torchcodec --index-url https://download.pytorch.org/whl/cu126
```

Pick the CUDA build your driver supports. Driver 560 supports CUDA 12.6.

## 2. Install the requirements

```powershell
uv pip install --python .venv/Scripts/python.exe --no-deps -r extra-req.txt
```

`requirements.txt` asks for `--no-binary=opencc`, which makes pip build opencc from source. That build fails on Windows without a C++ toolchain. Copy the file without that line and install the copy, which uses the prebuilt wheel:

```powershell
Get-Content requirements.txt | Where-Object { $_ -notmatch 'no-binary' } | Set-Content req-nobuild.txt
uv pip install --python .venv/Scripts/python.exe -r req-nobuild.txt
uv pip install --python .venv/Scripts/python.exe resampy
```

`resampy` isn't in the requirements, but the dataset step for speaker fingerprints imports it.

## 3. Download the pretrained models

All four files come from [XXXXRT/GPT-SoVITS-Pretrained](https://huggingface.co/XXXXRT/GPT-SoVITS-Pretrained) on Hugging Face:

| File | Unpack into |
|---|---|
| `pretrained_models.zip` | `GPT_SoVITS/pretrained_models/` |
| `G2PWModel.zip` | `GPT_SoVITS/text/`, giving `GPT_SoVITS/text/G2PWModel/` |
| `nltk_data.zip` | `.venv/`, giving `.venv/nltk_data/` |
| `open_jtalk_dic_utf_8-1.11.tar.gz` | the `pyopenjtalk` package folder, `.venv/Lib/site-packages/pyopenjtalk/` |

To check the models are in place, look for these files:

- `GPT_SoVITS/pretrained_models/v2Pro/s2Gv2Pro.pth`
- `GPT_SoVITS/pretrained_models/v2Pro/s2Dv2Pro.pth`
- `GPT_SoVITS/pretrained_models/s1v3.ckpt`
- `GPT_SoVITS/pretrained_models/sv/pretrained_eres2netv2w24s4ep4.ckpt`
- `GPT_SoVITS/pretrained_models/chinese-hubert-base/`

## 4. FFmpeg, twice

GPT-SoVITS calls `ffmpeg.exe` and `ffprobe.exe`. Put them in the GPT-SoVITS folder. The static "essentials" build from [gyan.dev](https://www.gyan.dev/ffmpeg/builds/) is fine for this.

`torchcodec` is a different matter: it needs FFmpeg's shared DLLs, and a static build doesn't have them. Without them it fails with a DLL load error. Get a shared build, such as `ffmpeg-n8.1-latest-win64-gpl-shared-8.1.zip` from [BtbN/FFmpeg-Builds](https://github.com/BtbN/FFmpeg-Builds/releases), and copy the DLLs from its `bin/` into `.venv/Lib/site-packages/torchcodec/`:

- `avcodec-62.dll`
- `avformat-62.dll`
- `avutil-60.dll`
- `swresample-6.dll`
- the rest of the DLLs in that folder

## 5. Patch two files for one GPU on Windows

GPT training uses Lightning's distributed strategy even on a single GPU. On Windows that means the `gloo` backend, whose `all_reduce` crashes with `0xC0000005`. The fix is to use the plain strategy when there is one GPU on Windows. The data sampler then has to cope with no process group. From the GPT-SoVITS folder:

```powershell
git apply path/to/atsuki-voice/patches/01-s1-train-one-gpu-windows.diff
git apply path/to/atsuki-voice/patches/02-bucket-sampler-no-process-group.diff
```

## 6. Point the scripts at it

```powershell
$env:GPT_SOVITS_ROOT = "C:\path\to\GPT-SoVITS"
```

Run every script in this repo with GPT-SoVITS's own Python, `$env:GPT_SOVITS_ROOT\.venv\Scripts\python.exe`. That environment already has faster-whisper, PyYAML and soundfile.

## Problems you may still hit

| Error | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'text'` | GPT-SoVITS imports its own folders as top-level packages | Put both the root and `GPT_SoVITS/` on `PYTHONPATH`. `scripts/common.py` does this. |
| SoVITS trains but no `.pth` appears | `SoVITS_weights_v2Pro/` doesn't exist, and saving is skipped without a word | Create the folder. `scripts/train.py` does this. |
| Japanese prints as `?` or crashes the console | `python -I` ignores `PYTHONIOENCODING` | `scripts/common.py` reconfigures stdout to UTF-8. |
| A download is a few bytes | A release URL that no longer exists | Check the file size before unpacking. |
