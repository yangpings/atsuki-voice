# Architecture, as the code actually does it

This was checked against GPT-SoVITS commit `6d51ffc`, model version `v2Pro`, by reading the training and inference code and comparing the weights before and after fine-tuning. It goes deeper than the overview in the README, and it corrects that overview in places.

## The parts

| Part | File | Size | Trained here? |
|---|---|---|---|
| GPT (text to sound tokens) | `s1v3.ckpt` | 77.6M parameters: 24 layers, 512 wide, 16 heads, 732 phonemes, 1025 sound tokens with end token 1024 | Yes, every weight |
| SoVITS (sound tokens to audio) | `v2Pro/s2Gv2Pro.pth`, plus the discriminator `s2Dv2Pro.pth` | About 67M parameters in inference form | Yes, except its quantizer and `ssl_proj` |
| HuBERT | `chinese-hubert-base` | | No |
| Chinese BERT | `chinese-roberta-wwm-ext-large` | | No, and it's used only for Chinese text |
| Speaker encoder | `sv/pretrained_eres2netv2w24s4ep4.ckpt` (ERes2NetV2) | One 20480-number embedding per clip | No |
| Mandarin pronunciation | `text/G2PWModel` | | No |

**Every saved checkpoint works with every other one.** Fine-tuning leaves SoVITS's quantizer and `ssl_proj` bit-identical to the pretrained file. So every SoVITS file (pretrained, or any of your saves) makes the same sound tokens that every GPT file was trained on, and you can pair any GPT with any SoVITS. The experiments in [languages.md](languages.md) rely on this.

## Training

### Dataset prep (`prepare_datasets/`, run by `scripts/prep.py`)

1. **Text.** `clean_text` turns each line into phonemes, with a map from characters to phonemes. BERT features are written for Chinese only, so `3-bert/` stays empty for Japanese and English.
2. **Audio.** Each clip is resampled to 32 kHz, and HuBERT features are taken from it.
3. **Speaker.** ERes2NetV2 embeds each clip from 16 kHz audio.
4. **Sound tokens.** The **pretrained** SoVITS's `ssl_proj` and quantizer turn the HuBERT features into tokens: 25 per second, from one codebook of 1024. These are GPT's training targets.

### SoVITS (`s2_train.py`)

| Setting | Value |
|---|---|
| Optimizer | AdamW, learning rate 1e-4, betas (0.8, 0.99) |
| Lower rate | The text embedding, text encoder and MRTE train at 0.4 times the rate |
| Schedule | ExponentialLR with gamma 0.999875 per epoch, so effectively constant |
| Frozen | The quantizer and `ssl_proj`, through `freeze_quantizer` |
| Trained | Everything else: the decoder, flow, reference encoder, speaker projection and text encoder |
| Losses | Adversarial, feature matching, mel L1 × 45, KL × 1, and the quantizer's commitment loss |
| Batches | 4 random 20480-sample slices, fp16, grouped by length (so batching is duration-aware) |
| Accumulation | None |
| This run | 360 steps (12 epochs of 30) |

`lora_rank` appears in the config but `s2_train.py` doesn't use it.

### GPT (`s1_train.py`, `AR/models/t2s_lightning_module.py`)

| Setting | Value |
|---|---|
| Optimizer | ScaledAdam |
| Learning rate | **A flat 0.002.** The config lists a warmup and cosine schedule, but `AR/modules/lr_schedulers.py` overrides it in code. |
| Accumulation | Built in: the weights update every 4 batches, so the effective batch is about 16 |
| Loss | Next-token cross-entropy on the sound tokens |
| Precision | 16-bit mixed |
| This run | About 45 updates in 15 epochs. The median weight moved 2.7% from the pretrained file, and the largest 13%. |

Neither model unfreezes anything in stages.

## Inference (`TTS_infer_pack/TTS.py`)

1. **Reference.**
   - The clip must be 3 to 10 seconds long.
   - Its audio, plus 0.3 s of silence, goes through HuBERT and the SoVITS quantizer to give the **prompt tokens**.
   - Its transcript is turned into phonemes **in the reference's own language** (`prompt_lang`), separately from the target text.
2. **Target text.**
   - It's split by `text_split_method`. `cut5` cuts at every comma, full stop, question mark and so on.
   - Pieces under 5 characters are merged.
   - Each piece gets a full stop if it has no end punctuation.
3. **Language routing.**
   - `en`: the English cleaner (g2p_en and CMUdict).
   - `all_zh`: the Mandarin cleaner (chinese2, G2PW, tone sandhi), with BERT.
   - `ja` or `zh`: runs of Latin letters go to the **English cleaner**, the rest to the chosen language. So Japanese text with English words in it also uses `english.py`.
4. **GPT.**
   - The input is the prompt's phonemes followed by the target's. BERT features are zeros for English and Japanese.
   - The decoder continues from the prompt tokens, with top-k 15, repetition penalty 1.35 and the seed.
   - **Each piece is generated on its own**, with the same prompt, so its rhythm is planned without the pieces around it.
   - GPT's token count fixes every duration and every pause.
5. **SoVITS.**
   - It decodes the tokens **together with the target phonemes**, so it shapes pronunciation as well as the voice.
   - The voice comes from the main reference and every aux reference: each gives `prelu(ref_enc(spectrogram) + sv_emb(speaker embedding))`, and they are **averaged with equal weight**. Their order doesn't matter, except that the first one also gives the prompt tokens.
6. **Joining.** Each piece is peak-limited, **`fragment_interval` seconds of silence (0.3 by default) are added after it**, and the pieces are joined.

So GPT doesn't control rhythm alone and SoVITS doesn't control the voice alone:
- GPT also carries some of the voice, through the prompt tokens.
- SoVITS also affects pronunciation, through the phonemes.

## Side effects worth knowing

- **`TTS_Config` rewrites `GPT_SoVITS/configs/tts_infer.yaml` every time a model loads.** `serve.py` switches that off.
- **The waveform isn't bit-exact across runs.** In one process, a fixed seed gives the same sound tokens, and so the same length, every time. Across processes the audio differs slightly (fp16 and CUDA noise, measured at 27 to 43 dB SNR). A regression check should compare phonemes and tokens, not file hashes.
