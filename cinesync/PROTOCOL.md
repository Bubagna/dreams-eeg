# Protocol, written before loading the model and before seeing any output (22 Dec 2026)

Question: does the released CineSync model (fMRI + EEG) use the EEG to reconstruct the clips?

**Data.** Subject 5, files as released, authors' code, no normalisation, no lag correction. The fMRI file is the one stored under sub-0001,
equal to the one of sub-0005 in 80 random volumes of 80. Test: clips 7560-8099 (S11E09-10), brain segments 5k to 5k+4 with k = clip - 2700.
This pairing is rebuilt from the dataset card, because the authors' json files are not released.

**Conditions**, same seed for the same clip: A right fMRI and right EEG; B right fMRI, EEG of another clip; C fMRI of another clip, right EEG;
D both of two different other clips. Donors come from the other test episode, at a similar position (within 48 s), at least 20 s from
each other, and below the 75th percentile of similarity with the target. So A against B is not helped by the position in the episode.

**Clips.** Evenly spaced over the 540. The number is fixed from the measured time per clip only, for at most about 24 hours of GPU.

**Main measure.** Rank of the true clip among the 540 test clips, SigLIP 2 cosine between generated and true video (mean of 33 frames, both
sides centred, conditions pooled). 0.5 is chance.
**Main contrast.** A - B. Second: C - D. Two-sided sign-flip test on blocks of about 96 s, interval from a block bootstrap.
**Positive control.** A - D above 0 with p < 0.05. If it fails, the EEG contrasts are not interpreted.
**Secondary.** Rank inside the episode, DINOv2 rank, SSIM, PSNR, 2-way and 50-way accuracy, mean colour and lightness. The authors' metric
module is not released: the n-way accuracy is rebuilt with ViT-B/16 and VideoMAE, as exact expected values. No correction for multiple tests.

**Conditioner, all 540 clips, no video.** Change of its output when the EEG or the fMRI is swapped; identification of the clip.
Secondary, declared here: EEG multiplied by 1e3, 1e4, 1e5, 1e6 (microvolts) and z-scored, on test and on training clips. This separates
"the model does not use the EEG" from "the released files have another unit than the training files".

**If the conditioner output is the same in A and B for (nearly) all clips**, B and D videos carry no new information about the EEG.
Then B is generated only for a small check, and the GPU time goes to A and C, which is the positive control for the fMRI.

## Fixed on 22 Dec 2026, 23:30, before any test video exists
- Measured: 414 s per video, deterministic for the same seed (bit-identical latents), 48.9 GB peak GPU memory, about 2 min to load.
- **14 clips x 4 conditions = 56 videos**, about 6.5 h. This fits before 07:30 with one hour left for another GPU job. The number comes from the time only.
- Order: `configs/main14.json`, clips shuffled with a fixed seed, each quartet in the order A, D, B, C. Generation stops at the end of the plan or
  at 07:30. Only complete quartets are scored. No intermediate scoring.
- The conditioner output differs between A and B in all 540 clips (0.24 % of its norm), so the "identical output" shortcut is NOT used.
- With 14 clips spaced by about 39 clips (2.6 min), the blocks are single clips.
- The class tokens are not scored: their heads are still random in the release. The conditioner is scored with a ridge regression across the two test
  episodes. This was changed after seeing the weights, before seeing any conditioner score.
- Two test generations were made on a training clip (6700) to measure time; they are not part of the sample.

## Change on 22 Dec 2026, 23:33, before any test video exists (no job has produced one)
The 14 quartets are replaced by **24 clips, 56 videos as before**: 4 quartets (A, C, B, D), fixed in advance and spread over the 540 clips, and
20 clips with A and C only. Plan: `configs/main24.json`; quartets and pairs alternate in the running order. `main14` is not run.
Reason: in float32, swapping the EEG changes the conditioner output by 0.0004 % of its norm, as much as setting it to zero. This counts as
"the same for (nearly) all clips", so B and D would mostly repeat A and C and leave the positive control weak.
**Positive control is now A - C** (effect of the fMRI) on 24 clips. A - B and C - D on 4 clips are descriptive only: pixel and latent
differences, compared with A - C. In bfloat16 the rounding differs between A and B (0.24 %), so those videos may drift apart without any information.
The figure shows the 4 quartets and 4 pairs drawn with a fixed seed. Added analysis: whether the EEG in other units identifies the clip.

## Note on 23 Dec 2026, 00:10
The other agent found that the released EEG of subject 5 jumps at the 0.8 s segment borders in all 20 episodes (24-31 times the normal step; subject 1
is continuous, about 1). It is not known yet whether the segments are out of order. So a null A - B on subject 5 cannot tell whether the model COULD read a
correct EEG. The measured statement stays: the output does not depend on which EEG enters, zeros included. Added to the conditioner analysis, before seeing its
output: the same swap and identification with the weights and the EEG of subject 1. The video plan does not change.

## Note on 23 Dec 2026, 00:20
Confirmed with an independent check (`scripts/check_segment_order.py`, runs 0, 12, 18, 19): in the released EEG of subject 5, segment i continues into i+2,
not i+1 (564 to 674 segments per run, against 14 to 63 for i+1; about half have no continuation nearby). In subject 1 it is always i+1. So the EEG segments of
subject 5 are in the wrong order, test episodes included, and "right EEG" in this experiment means only "the EEG the released files give to that clip".
A - B on subject 5 therefore cannot show whether the model could use a correct EEG. The interpretable check of that is the one on subject 1 (conditioner only).
A - C is not affected, because the order of the fMRI was checked on its own. The video plan does not change.
Correction to the note above: the earlier check of the fMRI order (runs matched to their videos) covered runs 0-17 only, not the two test runs. For the test
runs only the continuity in time was checked (neighbouring volumes are the most alike). A - C is itself the test of the pairing.

## Note on 23 Dec 2026, 04:42, before any score of the generated videos was read
A dry run with true clips in place of the videos showed that C is not at chance by construction: donors are chosen unlike the target, so a perfect
generator would give the target a rank of about 0.14 in C, not 0.5. So A - C shows that the video follows the fMRI, but its size overstates how well the
clip is recognised. Added: **A against 0.5**, for the four rank measures. The ranks inside the episode are the stricter ones, and knowing only the position in
the episode is worth about 0.576 in the earlier retrieval work on subject 1. Bugs fixed in the dry run: a pandas column name, and an infinite PSNR for identical videos.

## Note on 23 Dec 2026, 05:47, still before reading any video score
The identification test on the conditioner (ridge fitted on one test episode, 270 clips) fails even with the fMRI (0.518 [0.469, 0.564]), so it is too weak and
its EEG values are not evidence of absence. Added `scripts/identify2.py`, fixed before its results: ridge with the same penalty, fitted on training episodes
and scored on the two test episodes, rank inside the episode. (1) raw fMRI of subject 5, fitted on season 7 (2700 clips): tells whether the fMRI file holds the
clip and whether the method works. (2) fMRI tokens of the released subject 5 model, same split. (3) EEG tokens of the released subject 1 model, fitted on
S09E01-08 (2160 clips), EEG as released, x1e4, x1e6 (microvolts) and z-scored. If (1) fails, (2) and (3) are not interpreted.

## After the results, 23 Dec 2026, 06:39
All 56 videos scored at once. **The positive control A - C failed** on the main measure (+0.086 [-0.026, +0.193], p 0.15, 24 clips), so A - B and C - D on
the videos are not interpreted. No clips are added after seeing this. Post hoc and descriptive only: condition Z (right fMRI, EEG set to zero, same seed) on
the 4 quartets, to see whether A and B drift apart as much as A and Z do, which is what rounding alone would give.

Post hoc check 2, 06:40, asked by the coordinator after the failed control: 3 training clips drawn with seed 3 from the 4860 training clips of
subject 5, condition A only, seed 1000 + clip index. Purpose: does our way of generating give the right scene at least on clips the model was trained on?
Shown together with clip 6700, already generated for timing. Score: rank of the true clip inside its own episode. Four clips cannot prove anything.

Zero-EEG videos (job 977): mean pixel difference A-Z 7.5, A-B 8.8, B-Z 8.9, A-C 34.8 (0-255). identify2 on tokens (job 976): fMRI tokens 0.462 [0.424, 0.503];
EEG tokens subject 1: released 0.524 [0.498, 0.548], x1e4 0.492, uV 0.483, z-score 0.491. The ridge was fitted on clips the encoder was trained on, so this is not proof of absence.

Training clips (job 978): rank of the true clip inside its episode 0.985 (416), 0.985 (872), 0.799 (6642), and 0.227 for clip 6700. By eye the first two reproduce place, framing and
number of people almost exactly, 6642 the place only partly. No swapped condition was generated on training clips. Sheet: runs/train3/sheet.png

## 2026-12-23: weights removed from the Spark

`/srv/projects/DREAMS/data/CineSync` (58 GB) was deleted at Luigi's request, after the runs were finished.
To rerun, download again from Hugging Face: `Fudan-fMRI/CineSync` (`subject-01/1`, `subject-05/1`,
`mp_rank_00_model_states.pt`, plus `latest`) and `zai-org/CogVideoX-5b` (`vae/diffusion_pytorch_model.safetensors`).
Results in `~/dreams/cinesync/runs/` were kept.

## 2026-12-30: the pictures of CineBrain advance by 3.9623 s per clip

The pairing written above (clip k with segments 5k to 5k+4, from the dataset card) puts the pictures up to 10 s behind the fMRI and the EEG at the end of an episode
(`docs/01-cinebrain-data-check.md`). The test of the conditioner with swapped inputs does not depend on this. The scores against the true clip, on videos and on tokens, do.
