# English and Mandarin from a Japanese-only voice

The voice was trained on Japanese clips only, and Japanese already sounded right. English sounded like her, but with odd word stress, rhythm and pauses. Mandarin had never been checked. This is how both were improved without touching Japanese and without retraining.

The order was: lock Japanese, read the real architecture ([architecture.md](architecture.md)), measure each language, change one thing at a time, and let blind listening decide.

## 1. Lock Japanese first

Before changing anything, the working Japanese setup was archived exactly:
- the checkpoints and the references, in order, with the exact reference transcript
- every inference setting, the seed, the training configs, the GPT-SoVITS commit, the local patches and the package versions
- checksums of all of it

A 10-line regression set, including numbers and a date, was then saved as a baseline.

**The regression check.**
- **Strict test.** The phonemes SoVITS receives and the sound tokens GPT produces for every line must equal the baseline exactly.
- **Loose test.** The same length, and the waveform within 25 dB SNR.
- **Why not hashes.** The waveform isn't bit-exact across runs, so file hashes would give false alarms.
- **Leak check.** It runs English and Mandarin first, in the same process, so a text fix that leaked into Japanese would show up.
- **Proof it works.** It caught both deliberate changes made to test it: a different seed, and a different split.

It passed after every change below, including through `serve.py` as an app runs it.

## 2. One setup per language

Each language is a **branch** with its own checkpoints, reference clip and transcript, reference language, split, pause, sampling and text fixes (see `examples/branches.example.json`). This is plain routing by language, not a mixture-of-experts model.

- **Japanese** is the locked branch, so tuning English or Mandarin can't change it.
- **Reference stays Japanese.** The reference clip keeps its Japanese transcript and the `ja` label even when the target text is English or Mandarin.
- **Same files.** All three branches can share the same model files. Separate branches don't mean separate models.

## 3. What was measured

| Measure | What it shows | What it doesn't |
|---|---|---|
| Whisper error rate | Whether the words are clear | Stress, tone or naturalness |
| Speaker similarity, ERes2NetV2 cosine to the real clips | Very roughly, whether it sounds like the speaker | It's biased: v2Pro is conditioned on the same model. In blind listening it ranked two references the wrong way round, so it's a rough check only. |
| Internal pauses of 120 ms or more | Where the silences are, and how long | Whether they feel right |
| Final-pitch slope over the last 0.4 s | Whether statements fall at the end, in English | It means nothing in Mandarin, where the last syllable's tone sets the slope |
| Blind A/B listening | Everything that matters | It needs a listener: shuffled pairs, hidden names |

The development sets had 25 lines per language, and separate 15-line test sets stayed untouched until the end.

## 4. English

**Pauses came from the pipeline, not the model.**
- With `cut5`, every comma and full stop became a separate piece, made on its own, followed by 0.3 s of inserted silence.
- That's about 0.55 s at every comma, the same as at a full stop.
- A tail like "okay?" was spoken as a sentence of its own.

**The fix: a `sent` split.**
- It cuts only at sentence ends and glues very short tails to the sentence before.
- Pauses dropped from 0.52 s to 0.40 s on average.
- Two phrases that `cut5` broke stayed whole: "with a high of" had been heard as "with the highest", and "not Tuesday" as "Not this day".
- **Listening:** `sent` and `cut5` tied 4 to 4. The 0.3 s pause beat 0.15 s, 4 to 2. So `sent` with 0.3 s is the default, because it ties by ear and avoids the broken phrases.

**The reference clip mattered most for stress.**
- The listener flagged sentence endings: "free." should fall, and "Tuesday" sounded off.
- Measured, statements fell most clearly with clip 18 as the main reference. That clip itself *rises* at its end, so a reference's own ending isn't simply copied.
- **Listening:** clip 18 as main (aux 46 and 35) beat the old setup 6 to 4, and won all three lines flagged for their endings.

**The checkpoints were not the problem.**
- The pretrained GPT made 2 to 3 times more Whisper errors in English than the fine-tuned ones.
- By ear it never beat them: it lost 1 to 4 against e10+e8, and tied 3 to 3 with e15+e12.
- e10+e8 and e15+e12 tied 3 to 3, so English keeps the same files as Japanese.
- The Japanese fine-tune did not damage English.

**Text fixes** (`scripts/frontends.py`, English branch only):
- **Clock times.** GPT-SoVITS read "7:45" as "seven forty-five a.m.", inventing the a.m. and saying it "uh. em." with two full stops. It's now "seven forty-five", and "a.m." and "p.m." are spelled as letters.
- **Abbreviations.** "Dr." had been read as "drive".
- **Lighter stress on short function words.** CMUdict stresses "at", "you" and "have" in every sentence, and English gets no sentence-level features. **This lost 4 to 6 in blind listening**, so it's off by default and kept only as an option.

## 5. Mandarin

**Front end.**
- G2PW was loaded and working.
- One real error: 银行行长 was read as one word, so the tone-sandhi rule for repeated characters gave the second 行 a neutral tone. Splitting the word fixes it (`zh_fixes`).
- These were already right: 长大 zhang3, 还行 hai2 xing2, 一起 yi4 qi3 with sandhi, and 2027年 as 二零二七年.

**Split.**
- `cut5` inflated the pauses here too.
- **Listening:** `sent` won 5 to 3 on naturalness and tones.

**Checkpoints.**
- The pretrained SoVITS sounded much less like her (similarity about 0.71) and made far more errors.
- Among the trained pairs, e15+e12 narrowly won by ear.

**Still open** (generation slips, which need a fluent listener):
- a pause after 会议 that's too long
- weak final syllables: 五毛 heard as 吗, 四点半 heard as 吧

## 6. Held-out test sets

The recommended branches against the old default (reference 46, `cut5`, no text fixes), on lines never used during tuning:

| | Whisper error | Mean pause | Longest pause |
|---|---|---|---|
| English, recommended | 3.8% | 0.36 s | 0.50 s |
| English, old default | 6.5% | 0.59 s | 0.65 s |
| Mandarin, recommended | 2.1% | 0.31 s | 0.45 s |
| Mandarin, old default | 3.0% | 0.36 s | 0.58 s |

## 7. What wasn't changed, and why

- **No retraining.**
  - The pretrained GPT wasn't better in either language.
  - There are no recordings of the speaker in English or Mandarin, so a language-adapted GPT can't be trained honestly. Generated speech isn't ground truth.
  - More Japanese-only training isn't expected to fix English stress.
- **No change to the network.** Every problem found was a routing, text, split or reference issue.
- **Limits of the evidence.** The listening came from one listener, with 8 to 18 pairs per test. The results are directional, not statistically strong.

## Recommended setups

| | Japanese (locked) | English | Mandarin |
|---|---|---|---|
| GPT and SoVITS | e15 and e12 | e15 and e12 | e15 and e12 |
| Main reference | 46 | **18** | 46 |
| Aux references | 35, 18 | **46, 35** | 35, 18 |
| Reference language | ja | ja | ja |
| Target language | ja | en | all_zh |
| Split | cut5 | **sent** | **sent** |
| Pause | 0.3 s | 0.3 s | 0.3 s |
| Sampling | top-k 15, temperature 1, repetition penalty 1.35, seed 7 | same | same |
| Text fixes | none | **times, a.m. and p.m., abbreviations** | **split 银行行长** |
