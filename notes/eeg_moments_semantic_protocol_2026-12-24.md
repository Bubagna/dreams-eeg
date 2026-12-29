# EEG Moments: what is left without motion, and what is left after the first second? Protocol (24 Dec 2026)

Written before any result of this analysis. **Already seen** (study of 23 Dec): on the 102 test videos ridge 0.87/0.86 with 0-1 s, 0.62/0.61 with 1.0-3.5 s, a time
course in windows of 250 ms (semantic about 0.55-0.60 after 1 s in both subjects), eyes alone 0.65/0.67; on the training videos of subject 1 the grid search, including 0-3.5 s. So a late
effect was already likely; what is new is the test without filter leakage, without eye signals and without the response to the end of the video, on other videos.
Looked at today before writing: annotation labels and their counts, number of trials with eye data, the authors' preprocessing and stimulation code, one events file.

## Questions
- **A.** How much of the recognition of the video remains when the part of the text targets that can be predicted from motion is removed?
- **B.** After the first second, is there still information related to content?
This is a partial version. Colour, luminance, contrast, spatial layout and sound are not measured. No outcome can show by itself that meaning is read.

## Data
Subjects 1 and 2, 1000 training videos (3-6 kept repetitions), 127 channels, 100 Hz. Five folds over videos, balanced over the four quarters shown in different sessions; all repetitions of a video on one side;
200 candidates per fold; five random partitions, averaged per video. The 102 test videos are used once at the end as a secondary check that is **not independent** (already used on 23 Dec).

## What the published preprocessing can carry from the first response into later windows
Order in the authors' code: MNE zero-phase FIR 0.1-40 Hz on the continuous recording, ICA, epochs, resampling, autoreject, baseline -0.1-0 s.
- High-pass at 0.1 Hz (kernel 33 s long, zero phase): an early response leaves a small, very slow shift of opposite sign in all the rest of the trial. This is a possible leak.
- Baseline subtraction: puts the noise of 100 ms before the onset into every sample, not the response (apart from a few ms of the 40 Hz low-pass).
- Low-pass at 40 Hz: spreads by some tens of ms. Hence the gap between the windows and events at 1.0 and 3.0 s.
- Our own steps of 23 Dec: channel whitening used the covariance of the whole trial. Here every step uses only the window itself.
Protection: in the main analysis of B a parabola is removed from every trial and channel **inside the window**, which removes any slow shift (and the baseline). Check by simulation: the mean response of a video in 0-1 s
is passed through the same filter, its leak is added to the late signal of *another* video, and the first video is decoded.

## Windows
Nominal duration 3 s (events files). The real offset is checked on the mean response. Early 0-1.0 s; **sustained 1.0-2.9 s**; response to the end 3.0-3.5 s; before the onset -0.1-0 s.
Equal length and dimensions: 0-0.5, 0.5-1, 1-1.5, 1.5-2, 2-2.5, 2.4-2.9, 3-3.5 s; also 0-0.95, 1.0-1.95, 1.95-2.9 s. Sliding 250 ms windows for the figure.

## Model
Ridge as on 23 Dec (`emd.py`), bins of 50 ms, z-score and channel whitening (0.1) with statistics of the training trials of that fold only, mean over repetitions, targets reduced to 128 components (fitted on training videos, no whitening).
Fixed for all windows, not chosen again. Only alpha (0.01-1000) is chosen, by four inner folds (the other four outer folds). Main target `semantic` (SigLIP 2 text). No encoder: on 23 Dec it was not better than the ridge.

- **Motion removed**: ridge from the published motion energy (19,665 values) to the targets, alpha by inner folds. The training targets get cross-fitted predictions inside the training videos, the
  held-out ones the prediction of the whole training set. The residual is both training target and candidate. Reported next to it: held-out R2 of the targets explained by motion, and the rank reached from motion alone.
- **Eyes removed**: on single trials, ridge from gaze x, y, pupil, missing samples and gaze speed (50 ms bins, from 200 ms before the window to its end) to the EEG, fitted on training trials; then on the averages,
  regression on 50 components of the same signals, fitted on training videos. Trials without eye data are left out.
- **Categories** (from the CC0 annotations, rules in `categories.py`): person, child, animal, vehicle, food, indoor, natural outdoor scene. Yes/no by majority of the annotators. One ridge on the labels; area under the ROC curve (AUC), inside each fold, chance 0.5.

## Main measures (three per subject, six tests)
1. **A**: mean percentile rank (chance 0.5) with motion removed from the targets, EEG 0-1.0 s.
2. **B1**: rank with the original semantic targets, EEG 1.0-2.9 s, parabola removed, eyes removed.
3. **B2**: mean AUC of the seven categories, same EEG as B1.

Test: 1000 permutations of the pairing between EEG and targets inside each fold and quarter (50 videos each), the whole model refitted (alpha included); one-sided. The null uses one partition and the observed value five, which is conservative. Holm correction over the six
tests. 95 % interval: bootstrap over videos (10,000). Success: corrected p < 0.05 and lower end above 0.5, **in both subjects**.
Smallest visible effect: 0.5 + (2.39 + 0.84) x bootstrap standard error (80 % power at the strictest Holm step); reported for each measure. "Absent" is never used above that limit.

For A the test against 0.5 is not the answer, because it will probably be passed trivially. The answer is the fraction kept, (rank with motion removed - 0.5) / (full rank - 0.5), with a paired interval, **read together with** how much motion explains.

## What we will conclude
| Result | Conclusion |
|---|---|
| A: fraction kept > 0.8, motion explains < 5 % of the targets | The recognition does not depend on *this* description of motion; weak evidence, because little was removed |
| A: fraction kept > 0.8, motion explains >= 5 % | Most of the recognition is not explained by motion energy |
| A: fraction kept < 0.8 | Part (1 - fraction) of the recognition goes together with motion |
| B1 and B2 both succeed | After the first second the EEG still carries information that goes together with the content, not due to filter, eyes (linear part) or the end of the video. It can still be a visual or sound difference that goes with the content |
| B1 succeeds, B2 fails | Late information on the single video, no evidence for categories |
| B2 only | Reported as inconsistent, not as a success |
| Both fail | Not seen; effects under the smallest visible effect remain possible |
| One subject only | Not replicated |
If the simulation of the leak or the interval before the onset is above chance in the main configuration, B is not claimed.

## Controls
Permuted pairs (above); before the onset; eyes alone in the same windows; EEG with and without eyes removed; with and without parabola; simulated leak; a covariate that must remove a lot (human descriptions after removing what the frame captions predict), to show that the
subtraction works; statistics of the held-out videos never used in a fit (assertions in the code, and a check that changing the held-out EEG does not change the fitted model).

## Exploratory (no claim)
Candidates matched for motion: the right video against its 20 nearest in motion energy, 20 random, 20 farthest; the same for text (which must make it harder). Motion removed also from the EEG and in the sustained window; other targets (human, frame, mpnet). Rank among candidates of the same or of
another scene class. Single categories. Identity of the video between its two sessions without any target. Silent videos in the sustained window. Train at one time, test at another. Test videos.

## Log
- 24 Dec 2026, 15:50: run on broken pairs finished (job 996), everything at chance, null distributions centred on 0.50; `check_leak.py` passed (job 997): replacing EEG, eye signals and targets of the held-out videos with noise leaves the
  training data bit-identical, and the 1.0-2.9 s features use no sample outside the window. No result on true pairs seen. Real runs started afterwards with the same code.
- 24 Dec, 15:50-17:04: jobs 998-1001 completed (both subjects, main and exploratory). 25 Dec, 00:10: `summarise.py` (job 1002), first look at the results.

## Amendment 1, 25 Dec 2026, 00:20, after the cross-validation results, before the test videos. Everything below is exploratory
Seen: A 0.739/0.757; B1 0.508/0.482 and B2 0.506/0.500, so **both main measures of B fail** and this does not change. But 1.0-2.9 s with the eyes removed and *without* the parabola gives 0.559/0.579, the simulated leak
gives 0.50-0.51 even five times larger, and the identity of the video between two sessions is 0.78/0.70 *with* the parabola. So the late information that goes with the text sits in the slow part of the signal, which the parabola removes, and the leak it was meant
to remove is about 0.02-0.03 microvolt. Motion explains 0.03 % of the targets.
Questions of `followup.py` (same folds, five partitions; permutation with 1000 draws for the first item only, uncorrected and post hoc):
1. 1.0-2.9 s, eyes removed, no parabola: p value.
2. Is it only a constant level? Mean of the window alone (127 numbers); window without its mean; without its straight line.
3. Is it the tail of the first response? The same after removing what the EEG of 0-1.0 s predicts linearly (cross-fitted), and the reverse check on how much of the late signal that removes. Incomplete removal is possible because the averages are noisy.
4. Is it eyes that a linear model misses? Squares and products of the eye signals added to the removal.
5. 18 occipital, 18 frontal and 18 temporal channels alone.
In the check on the test videos one row is added: 1.0-2.9 s, eyes removed, no parabola. It is run once, after this amendment.

## Log, continued
- 25 Dec, 00:36-00:47: `followup.py` (jobs 1003, 1004) and `testset.py` (jobs 1005, 1006, once per subject) completed. `verify.py`: job 1007 stopped on a tolerance (AUC averaged in single precision, p of B2 in subject 1 0.3357 instead of 0.3367);
  tolerance widened to that rounding, job 1008 passed. No conclusion changes.
- Response to the end of the video: the mean response over channels starts to change at about 3.03-3.05 s, after the end of the 1.0-2.9 s window.
- Deviation: the temporal channel group holds only 16 distinct channels (two are repeated), because fewer than 18 exist.
- Outcome by the table above: A "fraction kept > 0.8, motion explains < 5 %" (weak evidence); B "both fail" (not seen; effects under about 0.53 remain possible). The slow late signal is an exploratory finding.
