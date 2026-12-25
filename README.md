# atsuki-voice

This repo shows how Atsuki's voice was cloned with [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) v2Pro from about 2.5 minutes of Japanese clips. Training took about 10 minutes on an 8 GB laptop GPU.

It holds the method only: scripts, settings, Windows fixes and what was learned along the way. It contains no audio, no transcripts and no trained weights. To make a voice of your own, bring clips you have the right to use (see [docs/source-clips.md](docs/source-clips.md)).

## How it works

GPT-SoVITS splits speech into two jobs, and each is done by its own model:

```
text ──► phonemes ──► [ GPT ] ──► sound tokens ──► [ SoVITS ] ──► 32 kHz audio
                          ▲                             ▲
           the reference clip's tokens:      the reference clip's voice,
           "carry on in this style"          plus a speaker fingerprint
```

| Part | What it is | What it does |
|---|---|---|
| Text front end | pyopenjtalk for Japanese, g2p for English | Turns text into phonemes. A Chinese BERT adds features for Chinese text only. |
| HuBERT | `chinese-hubert-base`, a self-supervised speech model | Turns each clip into features that describe what is said and how, largely apart from whose voice it is. |
| Speaker encoder | ERes2NetV2, new in v2Pro | Turns each clip into a fingerprint of the voice, so the clone matches the speaker more closely. |
| SoVITS | A VITS-based model with a 1024-entry codebook at 25 tokens per second | Its encoder compresses HuBERT features into sound tokens. Its decoder turns tokens back into a waveform in the speaker's voice. This is "how it sounds". |
| GPT | An autoregressive transformer, like a small language model that predicts sound tokens instead of words | Given phonemes and the reference clip's tokens, writes the tokens for new text in the same rhythm and mood. This is "what to say and how". |

Neither model is trained from scratch. Both start from GPT-SoVITS's pretrained base models, which already know how to speak, and are fine-tuned on one speaker's clips.

Each language then gets its own setup, routed by the language of the text. All three share the same two model files:

```
text + its language ──► Japanese: the locked setup, exactly as trained
                    ──► English:  its own reference clip, split and text fixes
                    ──► Mandarin: its own split and pronunciation fixes
```

[docs/architecture.md](docs/architecture.md) goes through what the code actually does in training and in speaking: what's frozen, the real learning rates, how the reference clips combine, and where pauses come from.

## The run

| Setting | Value |
|---|---|
| Source clips | 59 Japanese clips from one AI-made speaker, about 2.5 minutes, transcribed by Whisper large-v3 |
| GPU | RTX 3070 Ti Laptop, 8 GB |
| SoVITS | 12 epochs, batch 4, saved at 4, 8 and 12, starting from `s2Gv2Pro.pth` and `s2Dv2Pro.pth` |
| GPT | 15 epochs, batch 4, saved at 5, 10 and 15, starting from `s1v3.ckpt` |

| Step | Time |
|---|---|
| Dataset prep: text, HuBERT, speaker fingerprints, tokens | About 2 min |
| GPT training | About 1 min |
| SoVITS training | About 4 min |

Most of the evening went to installing and fixing the tools, not training. [docs/setup-windows.md](docs/setup-windows.md) has every fix so you don't have to repeat that.

**Result.** Whisper heard every test line almost word for word. The one slip was "Line twelve" heard as "Lightwell". The clone is close to the source but a little flatter. English sounds furthest from the speaker, because the speaker never said a word of English in the training data. See [Getting closer](#getting-closer).

## Steps

Set up GPT-SoVITS first with [docs/setup-windows.md](docs/setup-windows.md). Then run each step with GPT-SoVITS's own Python, from this repo's folder:

```powershell
$env:GPT_SOVITS_ROOT = "C:\path\to\GPT-SoVITS"
$py = "$env:GPT_SOVITS_ROOT\.venv\Scripts\python.exe"
```

1. **Collect the clips** into one folder as `atsuki_01.wav`, `atsuki_02.wav` and so on. `--match` keeps only names containing that text.

   ```powershell
   & $py scripts/collect_clips.py "D:\my-clips.zip" voice/raw --speaker atsuki --match Japanese
   ```

2. **Transcribe** them into a training list. Then open `voice/atsuki.list`, check every line against its clip, and fix or delete the wrong ones.

   ```powershell
   & $py scripts/transcribe.py voice/raw voice/atsuki.list --speaker atsuki --lang ja --models whisper-models
   ```

3. **Prepare** the dataset: phonemes, HuBERT features, 32 kHz audio, speaker fingerprints and sound tokens.

   ```powershell
   & $py scripts/prep.py --list voice/atsuki.list --wavs voice/raw --exp atsuki
   ```

4. **Train** SoVITS, then GPT.

   ```powershell
   & $py scripts/train.py --exp atsuki
   ```

5. **Speak** some test lines. `--ref-text` must be exactly what the reference clip says.

   ```powershell
   & $py scripts/synth.py `
       --gpt "$env:GPT_SOVITS_ROOT\GPT_weights_v2Pro\atsuki-e15.ckpt" `
       --sovits "$env:GPT_SOVITS_ROOT\SoVITS_weights_v2Pro\atsuki_e12_s360.pth" `
       --ref voice/raw/atsuki_46.wav --ref-text "<what the clip says>" --ref-lang ja `
       --aux voice/raw/atsuki_35.wav --aux voice/raw/atsuki_18.wav `
       --lines examples/lines.txt --out samples
   ```

6. **Check** that Whisper hears what you asked for. It tells you whether the words are clear, not whether the voice sounds right. Only listening tells you that.

   ```powershell
   & $py scripts/check.py samples --models whisper-models
   ```

## Other languages

A voice trained only on Japanese can still speak English and Mandarin, because the pretrained models know those languages. [docs/languages.md](docs/languages.md) shows how both were improved without touching Japanese and without retraining. The steps were: lock Japanese with a regression check, measure each language, change one thing at a time, and decide by blind listening. In short:

- **Splitting caused the pauses.** By default GPT-SoVITS cuts at every comma (`cut5`), makes each piece on its own and adds 0.3 s after it. The `sent` split cuts only at sentence ends and glues short tails like "okay?" to the sentence before.
- **The reference clip shaped English stress.** A different reference made her statements fall at the end, and it won blind listening.
- **Text fixes, per language.** English got clock times ("7:45" had become "seven forty-five a.m."), "a.m." and "p.m.", and "Dr.". Mandarin got a word split for 银行行长, which had a wrong neutral tone.
- **No retraining helped.** The pretrained GPT was worse at English than the Japanese fine-tune, and there were no English or Mandarin recordings of the speaker to train on.

On unseen test lines, English Whisper errors fell from 6.5% to 3.8% and the average pause from 0.59 s to 0.36 s, while Japanese stayed token for token the same.

`synth.py --branches <file> --branch <name>` reads one complete setup per language, so tuning English can't change Japanese. `examples/branches.example.json` holds the setups that came out of this. Pass `--split` and `--pause` directly to change only those.

**In an app.** `scripts/serve.py` keeps the model loaded and speaks requests through the branch file, one JSON line in and one out, so an app can start it once and send it each sentence. Atsuki uses it this way: its three `CLONE_VOICE_*` settings point at GPT-SoVITS, the branch file and `serve.py`, and Kokoro reads the message whenever the worker isn't running.

`scripts/frontends.py` holds the text fixes. Each one applies only inside its own branch, so Japanese, whose English words also go through the English cleaner, is never affected. There's also an option to unstress short words such as "at" and "you". It lost in blind listening, so it's off.

## Getting closer

These are listed cheapest first.

1. **Try other reference clips.** The reference sets the mood of every line, and changing it costs nothing. Compare three or four by ear.
2. **Compare checkpoints.** Training saves the voice at several points:
   - Earlier saves are steadier but sound more generic.
   - The last save sounds most like the speaker, and is a little more likely to sound stiff or glitch on lines unlike the training clips.
   - A middle save is sometimes the most natural.
3. **Tune the settings.** `--speed`, `--temperature` and `--top-k` trade steadiness for liveliness.
4. **Use more audio.** This is the only big fix. Ten minutes or more of clean clips from the same speaker beats every setting above.

## Credits

- [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) by RVC-Boss, MIT License. The files in `patches/` are small changes to it.
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper), running OpenAI's Whisper large-v3, for transcripts and checks.

## License

MIT, see [LICENSE](LICENSE). The license covers this repo's scripts and docs, not any voice you train with them.
