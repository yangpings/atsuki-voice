# Source clips

The voice is only as good as the clips it learns from. This repo ships no clips. Bring your own, and use only clips you have the right to use, such as your own recordings or licensed clips. If a license limits the voice to personal use, keep the trained voice personal too.

## What makes a good set

- **One speaker.** Every clip is the same voice and the same character.
- **Clean.** No music, sound effects, reverb or background noise. If there's music, remove it before you start, for example with the UVR5 tool in GPT-SoVITS, because the model will learn it as part of the voice.
- **Short.** Most clips are 2 to 5 seconds, and each is one sentence. Split longer recordings at pauses.
- **Enough of them.** This run used 59 clips, about 2.5 minutes in total. That's enough to copy the voice, and 10 minutes or more picks up noticeably more of the breath, the rhythm and how sentences end.
- **One language.** This run was all Japanese. The model can speak other languages, but less like the speaker, because it never heard them speak those languages.
- **Varied mood.** A range of emotions, so the model doesn't learn only one tone.
- **Accurate transcripts.** `scripts/transcribe.py` drafts them with Whisper. Read every line against its clip, then fix or delete the wrong ones. One line was deleted in this run, because a transcript that doesn't match its audio teaches the model the wrong sounds.

## Picking the reference clip

When it speaks, the voice copies its rhythm and mood from one reference clip taken from the set. Pick a clip that:

- is 3 to 10 seconds long, which GPT-SoVITS requires
- ends cleanly, with no breath or cut-off word
- has the mood you want most lines to have

Which clip you pick changes the result more than anything else at this stage. Make the same lines with three or four candidate references and compare them by ear before you settle on one. A sad or confused reference makes every line sad or confused.

Two or three more clips can be passed with `--aux`. They help the voice match the speaker without changing the rhythm, which still comes from the reference.
