# EEG Moments: is the failure on CineBrain due to the data or to our method? Protocol (23 Dec 2026)

Written before any EEG result of any kind (the EEG files were still downloading). Seen so far: file lists, the authors' code, the presentation
order, the text annotations. Changes are appended at the end with date and reason; the text above them is not rewritten.

## Data
- OpenNeuro ds008257 (CC0), published preprocessed trials: 128 channels, 0.1-40 Hz, blinks removed with ICA, bad trials rejected, baseline
  -0.1 to 0 s, -0.1 to 3.5 s, 500 Hz. Trial: 1 s blank, 3 s video with sound, 0.25 s blank, 1.5 s for blinking; fixation cross always on.
- Split from the annotations file (`set` field) and from the authors' code: videos 1-1000 training (6 repetitions), 1001-1102 test (24).
  Each session shows one quarter of the training videos 3 times and all test videos 3 times, in a new random order. Checked on the order
  files of subjects 1 and 2: no run is repeated, the mean position of a video in odd and even sessions is unrelated (r 0.20 and -0.04; run -0.04, -0.06).
- The videos themselves are not used: their terms of use can only be accepted by Luigi.

## Targets (all from the CC0 metadata)
- **semantic (main)**: SigLIP 2 text tower, the model used for CineBrain; mean of 5 human descriptions and 5 automatic captions of the middle frame.
- Secondary: human descriptions only; frame captions only; MPNet on the human descriptions; motion energy (published features, log, averaged over time);
  sum of the z-scored semantic and motion scores. `spoken_transcription` is a spoken *description* by an annotator, not the speech in the video, so
  it says nothing about the sound and is not used.

## EEG
- Linear model: every fifth sample (100 Hz), z-score per session, channel and time with mean and SD of the *training* trials, clip at 5 SD, optional
  channel whitening (0.1 shrinkage), bins, mean over repetitions. Encoder: scaling steps of the CineBrain code, see `eeg_moments/net.py`.
- Choices are made only on the 1000 training videos of subject 1, five folds over videos (balanced over quarters), 200 candidates, criterion mean
  percentile rank. Grid of the ridge: whitening 0/0.1; window 0-1 or 0-3.5 s; bins 20/40 ms; target PCA 32/128/512, target whitening 0/0.5; alpha 0.01-100.
  The same grid is searched separately for every target and for the eye signals.

## Models and main measure
Measure for all: mean percentile rank of the right video among the 102 test videos (chance 0.5, same formula as for CineBrain), one-sided
permutation of the video labels (10,000), 95 % interval by resampling videos. One main number each:
1. **Positive control, no stimulus features**: correlation of the mean response in odd sessions with that in even sessions, 0-3.5 s.
2. **Ridge**, semantic target, all repetitions averaged.
3. **Encoder, CineBrain configuration unchanged** (`runs/encoder_final/frozen.json`: 32 dimensions, 750 steps, 5 seeds), trained on single trials,
   output averaged over the repetitions. Necessary changes are listed at the top of `net.py`.
Success for each: p < 0.05 and lower end of the interval above 0.5.

Secondary, not decisive: top-1, top-5, median rank; 1, 2, 4, 6, 12 repetitions (200 draws); other targets; a **tuned encoder** chosen by
cross-validation from the ten configurations in `enc_cv.py`, same test.
Comparison encoder - ridge: paired on the same videos, sign-flip p (two-sided) and interval.

## Controls
- Broken pairs in training, whole model refitted: 1000 times for the ridge, 20 times for the encoder. Must give 0.5.
- EEG before the onset (-0.1 to 0 s). Must give chance. Limits: only 100 ms, already baseline-corrected, and the 40 Hz filter can carry a little of the response back.
- Eye signals only (gaze x, y, pupil, missing samples) in the same ridge, own grid; EEG after removing what 50 eye components predict linearly.
- Occipital (O, PO, I) against frontal (Fp, AF, F) channels, same number; paired difference.
- Sound: train on the 968 training videos with sound, retrieve the 32 silent training videos among themselves. A rank above chance cannot come from
  sound. Low power: a failure means nothing. Reference: 32 random videos with sound, 100 draws.
- Time course with windows of 250 ms: descriptive.

## Bridge with CineBrain
Encoder with the CineBrain configuration trained on 2000 single trials (1000 videos x 2; CineBrain had 2152 clips once) and tested on one trial.
CineBrain gave 0.510 (subject 1), 0.505 (subject 2), together 0.507 with interval 0.44-0.57. Also with the first second hidden, because in a
continuous film there is no onset after a pause. This isolates only quantity, repetitions and onset, not the scanner, the length of the film or the similarity of the candidates.

## Learning curve (only if model 2 or 3 succeeds)
Videos 250/500/1000 x repetitions 1/2/3/4/6; 20 random draws for the ridge (alpha chosen inside each draw), 5 for the encoder (one seed each);
test with all repetitions and with one. Contrasts with equal trials: 1000x1 against 500x2 and 250x4; 1000x3 against 500x6. Intervals over test videos only.

## What we will conclude
| Positive control | Ridge | Encoder | Conclusion |
|---|---|---|---|
| fails | any | any | Data or our reading of them not usable; nothing about CineBrain |
| ok | fails | fails | The identity is in the EEG but these text targets are not reached; nothing about CineBrain |
| ok | ok | ok | The method works on EEG with short, repeated, synchronous stimuli. The failure on CineBrain then depends on its data or conditions; the bridge says whether one trial and 2000 examples would have been enough |
| ok | ok | fails, or clearly worse (paired p < 0.05) | The encoder is at least part of the problem |
| ok | fails | ok | The linear baseline was the weak part; read as the previous line but one |
Bridge: if its interval is above 0.5 and its rank above 0.57 (upper end on CineBrain), the same amount of data of this kind would have been enough and the CineBrain
result is worse than expected from quantity alone. If it lies between 0.5 and 0.57, the CineBrain tests could not have seen such an effect reliably and their failure does not point
to a defect. In no case is the difference attributed to a single cause.
If the eye signals alone reach the EEG rank, or if removing them brings it to chance, the result is not called a reading of visual brain activity.

## Replication
Same code, same `frozen.json`, subject 2, once. The rule for each model is the same. The two subjects are reported separately and as a mean.
Each subject is tested once (`final.py` refuses a second run). A real error found afterwards is corrected and declared.

## Amendment 1, 23 Dec 2026, before any EEG result
- **Motion energy.** The published features are not what the plan assumed: 6555 filters x 3 bins of 1 s, already z-scored over the three bins of each video, so the
  absolute amount of motion is lost. No log and no averaging over time: the 19,665 values are used as one vector and reduced with the same PCA grid.
  This target only says how motion changes within the 3 s, so it is weaker than planned, and stays secondary.

## Amendment 2, 23 Dec 2026, after the integrity check, before any EEG result
- The published files hold 127 channels (not 128) and 1800 samples (-0.1 to 3.498 s). Subject 1: 8065 trials of 8448, no NaN, no duplicate; training videos with
  3/4/5/6 kept repetitions: 2/30/212/756; test videos with 21-24. All MD5 sums match.
- Channel groups by the names actually present: occipital O, PO, OI, POO (18); frontal Fp, AFp, AF, AFF, F, of which 18 evenly spaced are used.

## Amendment 3, 23 Dec 2026, 11:20, after the first cross-validation results on the training videos, before any look at the test videos
Seen: ridge, semantic target, about 0.75 in cross-validation; encoder in the CineBrain configuration 0.527 on the same folds. The three main numbers and
their rules do not change. Added because the gap has to be explained:
- **Second list of encoders** (`enc_cv.py`, list 2) with one suspected cause each. The CineBrain encoder averages over 0.5 s, uses one output layer for all frames and averages
  the frames, so a response locked to the onset loses its latency. `flat` and `fine` give the output layer the order in time (0.5 s and 0.1 s bins); `linear` removes the hidden layers and
  keeps the contrastive loss. Combined with the z-scored input and with averaged trials. The best of this list in cross-validation becomes the **repaired encoder**, tested as a secondary model.
- `diag_linear.py`: ridge on what each step of the encoder leaves (training videos only).
- **Bridge, linear models too**: on CineBrain the ridge gave 0.517 (interval 0.48-0.55) and 0.516 (0.48-0.56). Same 2000 single trials, one trial in the test: ridge of this study, also with 0-3.5 s and with 1.0-3.5 s
  (no onset), alpha by cross-validation inside the 2000 trials; and the ridge with the CineBrain settings (10 Hz waves, power in five bands, alpha 100). The tuned and repaired encoders are also
  trained on the same 2000 trials. The reading of the bridge written above applies to the ridge as well, with 0.56 as upper end.

## Amendment 4, 23 Dec 2026, 11:47, before any look at the test videos
Seen, all on the training videos of subject 1: the encoder with a time-resolved output layer (`fine`) reaches 0.68-0.77 against 0.53 of the CineBrain configuration; ridge on the input of the encoder
averaged over 3 s gives 0.56, with 40 ms bins 0.64.
- The learning curve of the encoder uses the **repaired** encoder and not the CineBrain one, whose level is too low to show a curve.
- Broken pairs also for the repaired encoder (10 times).
- **Exploratory, afterwards, on CineBrain**: the `fine` output layer, everything else as in the frozen CineBrain configuration, leave-episodes-out on the eight *training* episodes of subjects 1 and 2
  next to the original encoder. The CineBrain test episodes stay closed. It asks whether that defect alone explains the failure there. It is a check on training data, not a new test.
- Before subject 1, `final.py` runs once on "subject 99": the same EEG with the test labels scrambled inside each session, to find errors in the code without seeing any result.

## Log
- 23 Dec 2026, 12:12: run on scrambled labels finished (job 991), every test value at chance; code not changed afterwards. `frozen.json` sha256 starts with bd93fa5b. Subject 1 started.
- Seen before the test, in the cross-validation inside the 2000 single trials (training videos of subject 1): one trial, ridge 0.655 with 0-1 s, 0.623 with 0-3.5 s, 0.523 with 1.0-3.5 s.
- 23 Dec 2026, 12:16: first half of the output of subject 1 read (positive control, ridge and its controls). No error seen, nothing changed; subject 2 queued with the same code and the same `frozen.json`.
- Subject 1 finished 12:58 (job 992), subject 2 finished 13:43 (job 995), CineBrain training-episode check finished 13:52 (job 994). Each subject tested once; no code or setting changed between the two.
- After the tests only `emd.py` was touched (pandas imported inside `load`, so that `combine.py` runs on the Mac); the hashes in `frozen.json` refer to the version used.
- Clarification: the grid chose the window 0-1.0 s for the ridge, so the main result of the ridge uses the first second only, while the encoders see 0-3.5 s. The rows of the bridge do not differ by one factor each:
  "ridge as on CineBrain" changes window, bins, features, dimensions and alpha together.

## Note, 30 Dec 2026
The CineBrain values quoted here (0.510, 0.505, 0.517, 0.516 and the check on the training episodes) come from wrong pairs of EEG and picture (`docs/01-cinebrain-data-check.md`).
The bridge can no longer be used to explain a failure on CineBrain. The results on EEG Moments do not change.
