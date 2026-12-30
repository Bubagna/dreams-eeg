# CineBrain subject 1, prepared for EEG-to-video retrieval

> **Warning, 30 December 2026: `clip`, `siglip_row` and `video` in `index_s9.csv` pair the EEG with the wrong pictures for most of each episode.** Video clip i starts at
> i x 95 x 1001 / 24000 s of film (3.9623 s per clip) and not at 4 x i s, so the pictures are 4 s behind after about 7 minutes and about 10 s behind at the end.
> The EEG itself is cut correctly with respect to the sound. See [`docs/01-cinebrain-data-check.md`](../docs/01-cinebrain-data-check.md). The text below is the original one.

Season 9 only for the EEG (episodes S09E01-S09E10). Season 7 is left out: its EEG could not be matched to its videos.
Code: `~/dreams` on this machine (`scripts/prepare_eeg_s9.py`, `scripts/embed_siglip.py`, `scripts/check_outputs.py`).

| File | Shape | Content |
|---|---|---|
| `eeg_s9_200hz_uv.npy` | (2690, 64, 800) float32 | clip x channel x sample, 200 Hz, 4 s, microvolts. No clipping, no artefact rejection, no normalisation |
| `eeg_s9_peak_uv.npy` | (2690, 64) float32 | largest absolute value per clip and channel, to choose a rejection threshold |
| `eeg_s9_train_stats.npz` | `mean`, `std`: (64,) | per channel, training clips only |
| `index_s9.csv` | 2690 rows | one row per EEG row, same order |
| `siglip2/clip_embeddings.npy` | (5400, 1152) float32 | normalised mean of the frame embeddings, row = clip number 0..5399 |
| `siglip2/frame_embeddings.npy` | (5400, 8, 1152) float32 | normalised, frames 2, 6, ..., 30 of 33 (8 fps) |
| `siglip2/caption_embeddings.npy` | (5400, 1152) float32 | secondary, see below |
| `siglip2/meta.json` | | model, revision, settings |

**The EEG and the embeddings have different row numbers.** Use `siglip2/clip_embeddings.npy[index.siglip_row]`.

## Split
Whole episodes: train S09E01-S09E08 (2152 clips), test S09E09-S09E10 (538 clips).

## Timing
The released EEG segments start at the first scanner marker (checked against the raw recordings: 20 of 20 episodes, lag 0.00 s).
The video starts `videoStartTime` later (1.72 to 1.97 s in season 9, from `beh_data.zip`). Each episode was shifted by its own
value (`video_delay_s`) before resampling. The last clip of each episode loses its end and is dropped (269 clips per episode).
No physiological delay is included: the brain response comes some 100 ms after the stimulus.

`alignment_verified`: a decoder of the audio envelope, fitted on other episodes, ranks the right video first among all videos
at a lag of 1.2-2.0 s. `alignment_z_released` and `alignment_z_raw` give the strength on the released and on the raw EEG.
The two test episodes had a single fixed check on the released EEG (z 3.2 and 3.5, right video first of 30).

## Good to know
- 80 % of the training clips and 95 % of the test clips exceed 150 uV in at least one channel.
- All 5400 captions are longer than the 64-token limit (median 263 tokens): the embedding sees about the first quarter. Lower-cased.
- Neighbouring test clips look alike: mean cosine 0.94 at distance 1, against 0.79 for random pairs. Exact top-1 is a hard target;
  report top-5 and the rank as well.
- `sub-0001/fMRI_preprocessed_data.tar` follows seasons 7 and 11, not 7 and 9: do not pair it with this EEG.
