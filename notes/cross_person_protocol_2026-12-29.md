# Does a model trained on other people save recording time in a new person? Protocol (29 Dec 2026)

Written before any model was trained on one person and used on another in EEG Moments. Changes go to the log at the end with date and reason; the text above it is not rewritten.

## Already seen
Within-person results of all six people on these 1000 videos (first second: one ridge 0.707, two-part ridge that favours the back of the head 0.734; repaired encoder 0.77 on subject 1, tuned there). Subject 1, learning curve on the test videos:
at equal trials more different videos were better for the ridge. PAIR: power templates from the other 19 people recognise the clip (0.54 and more per recording). No cross-person number exists for EEG Moments.

## Data
**EEG Moments**: six people, 127 channels, only the 1000 training videos (5331-5722 kept trials each). The rows of the 102 test videos are never read from the arrays of subjects 1-2 and do not exist in those of 3-6.
**Time.** One trial takes 1 s blank + 3 s video + 0.25 s blank + 1.5 s for blinking = 5.75 s. "Minutes" = kept trials x 5.75 s: rejected trials (about 5 %), breaks and cap time are not counted.
| minutes of the new person | 0 | 10 | 30 | 60 | 120 | 240 | all |
|---|---|---|---|---|---|---|---|
| trials | 0 | 104 | 313 | 626 | 1252 | 2504 | about 4560 (7.3 h) |

## Design
Each person P is the new one in turn; the other five are "the others". Five folds over the videos (`folds(seed=100)`, balanced over the quarters that were shown in different sessions).
- **Test**: the trials of P on the 200 videos of fold f. **The videos of fold f are removed from everything else: from the others, from the calibration of P, from the PCA of the targets, from every mean, SD and covariance.**
- **Calibration**: nested random subsets of the trials of P on the other 800 videos. "Variety first": one random trial of every video in random order, then a second one, and so on. The same trials for all models.
  The others saw these 800 videos too. No primary model is told that two people saw the same video beyond the common target vector.
- 10 random draws for the linear models, the first 3 of them for the networks. "All" has one draw.
- Score: mean percentile rank of the right description among the 200 (chance 0.5, ties half), from the mean of all kept presentations (3-6) of the tested video. Secondary: one presentation.
- Targets: SigLIP 2 text vectors as before, PCA on the 800 training videos (128 components linear, 32 network, as in the earlier studies).

## Normalisation, the same for every model
z-score per channel and time, clip at 5 SD, channel whitening (shrinkage 0.1), z-score again. For the new person mean, variance and covariance come **only from the calibration trials**: session values are pulled towards the values of all calibration
trials with a weight of 50 trials, so that few minutes give one common scale and many minutes give one per session. The others: the same formula on their trials of the 800 videos.
At 0 minutes the new person gets the average statistics of the others. Whitening each person with their own covariance is what the literature calls Euclidean alignment; here it is part of all models.

## Models
- **(c) linear, own data**: ridge on 0-1.0 s, 50 ms bins, video means. Choices: alpha (9 values, 0.1 to 1000), equal weight of all channels or emphasis on the 35 channels from the P row backwards (two-part kernel with lambda 0.1, from the electrode study).
- **(d) linear, own data and others**: the same ridge on the rows of all six people, rows of the others weighted w = 0.001, 0.01, 0.03, 0.1, 0.3, 1 against the new person. Choices: alpha, channel emphasis, w, and one alignment option: none, or a rotation of the channels of each person that brings the mean
  response over all videos (which needs no labels) onto that of the others (Procrustes, pulled towards no rotation with weight 0.01).
- **(a) network from zero**: `fine` encoder of `net.py` (0-3.5 s, z-scored input, averages of 1-6 trials of the same person and video), calibration trials only. Choices: steps 100/300/750 x normal or strong regularisation (dropout 0.7, channel dropout 0.3, noise 0.3).
- **(b) network pre-trained on the others, then adapted**: the same network on the trials of the five others (trials of the same video are never negatives of each other), 1000 or 3000 steps; then all weights are adapted on the calibration trials. Choices: learning rate 1e-4/3e-4/1e-3 x steps 100/400.
  Three seeds; the unit outputs of the three networks are averaged before scoring, for (a) and (b) alike.
(a) and (b) have six choices each. (d) has more choices than (c), but choosing among more costs data-free noise only, because of the next point.

**Choice of the settings, never with the new person and never with the held-out videos.** For every pair (P, f): two (networks) or four (linear) of the other people play the new person, with the remaining four as "the others", training on three of the four remaining folds and testing on the fourth. P is absent, fold f is absent.
The best mean rank decides, separately for every amount of calibration. The networks are tried at 104, 626 and 2504 trials with one seed; 313 and 1252 use the mean of the two neighbouring amounts, "all" uses 2504.

## Primary comparisons
**(b) - (a) and (d) - (c) at 10, 30, 60 and 120 minutes: 8 comparisons.** Mean difference of the rank, one value per person. p = the larger of (1) two-sided t test over the 6 people, (2) two-sided bootstrap over the 1000 videos (10,000, the same videos in all people). Holm over the 8.
Interval: t over the people (5 degrees of freedom) and bootstrap over videos; both are shown, the wider one counts.
| Verdict for each amount | Rule |
|---|---|
| **Helps** | Holm p < 0.05, difference > 0, positive in at least 5 of 6 people |
| **Hurts** | the same with the opposite sign |
| **No relevant help** | not "helps", and the upper end of the wider interval is below 0.02 |
| **Undecided** | everything else |
0.02 is the difference called negligible in the electrode study. A "helps" smaller than 0.02 is called small.
Overall: pre-training helps [passage about unpublished plans removed] if one of the two pipelines "helps" at 30, 60 or 120 minutes, **and** with it the better of the two pipelines with the others beats the better of the two without (envelope below).
**Smallest visible effect**: (t(0.975, 5) + t(0.8, 5)) x SE = 3.49 x SD of the six differences / sqrt(6), without correction. If the SD is 0.010-0.015: 0.014-0.021; at the strictest Holm step about 0.024-0.036.

0 minutes: (b) and (d) against chance, Holm over 2, same p. Not a comparison with (a), (c), which are at 0.5 by definition.

## Minutes saved
Baseline = the higher of the group curves (a) and (c) at each amount (this favours "from zero"). It is made monotone, interpolated linearly in the logarithm of the minutes, from 0.5 at 1 minute (an assumption that only matters below 10 minutes).
For X = 10, 30, 60, 120 minutes with pre-training: Y = minutes the baseline needs for the same score, for (d) and for (b). Also (d) against (c) alone and (b) against (a) alone. 95 % interval: bootstrap over people and videos together (5000). Y above the last point is given as "more than 7.3 h", not extrapolated.
The sentence "X minutes with pre-training give what Y minutes give from zero" is written only if the lower end of the interval of Y is above X. Otherwise we say that the curve does not allow it.

## Controls
1. **Leak**: the EEG of all six people for the videos of fold f and their target vectors are replaced by noise: every array that enters a fit must stay bit-identical, for the linear models and for the inputs of the networks. Also an explicit check that the sets of videos are disjoint, in every run.
2. **Broken pairs**: videos and targets permuted inside fold and quarter, whole pipeline with the settings chosen on true pairs: all four models must give 0.49-0.51 in the mean over the six people.
3. **Before the onset**: only -0.1 to 0 s, already baseline-corrected: must be at chance.
4. **Wrong lessons**: the others get permuted targets, the new person the right ones. If this helps as much as true pre-training, the gain does not come from what the others teach about content. For (b) and (d).
5. Candidates of the same quarter only (50), so that the session cannot help.
6. **Eyes**: the same 35 posterior channels only; eye signals alone as input, from others to new person; and eye signals regressed out of the EEG (from 60 minutes on).
7. At "all", (c) must be close to the earlier 0.734 (two-part, eyes removed), otherwise the baseline is too weak.
If control 1, 2 or 3 fails for a model, nothing is claimed for it.

## Secondary, linear unless stated
- **S1. One presentation** in the test, all four models.
- **S2. Shared videos used explicitly**: rotation of the channels estimated from the responses to the *same* calibration videos. [passage about unpublished plans removed] A different question, reported apart.
- **S3. How much a leak would give**: the others keep the videos of fold f. Not a result, a warning.
- **S4. New videos** [passage about unpublished plans removed]: 313 calibration trials on videos that the others also saw, against 313 on videos they did not see; the others keep 400 videos in both cases.
- **S5. Another day**: calibration from sessions 1-4 only, test on trials of sessions 1-4 or 5-8 (other days, same videos).
- **S6. Number of others**, 1 to 5. Exploratory. **S7. 0 minutes with unlabelled EEG** of the new person for the normalisation.
Secondary p values are not corrected and carry no verdict.

## PAIR
**Is it a sensible second test?** Partly. For: 20 people, so the variation between people is measured much better than with 6; another laboratory, cap and film material. Against: every clip has the same position in all recordings, there is no text vector per clip, and what can be tested on clips never seen is only the category (AUC 0.54-0.55
within a person). So it tests the direction of the effect, not the minutes saved.
- **P1 (linear)**: new person P, tested recording t, held-out block b (47 clips, first three left out). Train on other blocks only: P's other recordings (0, 50, 100, 200 trials in presentation order, 400 = both), the other 19 people (blocks other than b, all recordings). Input: the watch epoch, V and P features of `pair.py`, whitened per
  recording without labels (all its trials, the same for both models). Ridge on the class labels, AUC inside the block, mean over five targets (20 classes, 4 classes, human, face, fast; attributes reordered). Settings chosen on 4 of the other people with P and block b absent.
  Main comparison: own + others against own alone at 200 and 400 trials (Holm over 2): t over 20 people, and permutation of the labels inside blocks for each value against chance.
  Position control: labels taken from the clip with the same trial number in another block must give chance.
- **P2: does PAIR help EEG Moments?** The 20 people enter (d) as a third group with its own weight (0.001 to 1, or absent): 60 common channels, 0-1.0 s after onset in 50 ms bins, average of the common channels as reference on both sides, target = SigLIP 2 vector of the class name. (d) with against without PAIR at 0, 10, 30, 60, 120 minutes. No network version (declared limit).

## What will not be concluded
Six people from one laboratory, who enter each other's training sets, so the six differences are not fully independent and the t test is somewhat optimistic. Same cap, amplifier and videos: a new person in another laboratory is a harder case, so the gain found here is more an upper than a lower limit. Watching only: nothing about imagery or dreams.

## Order
Code; control 1; whole code on broken pairs; choice of settings; true pairs once; summary; independent recomputation; figure. Code `~/dev/dreams/cross_person/`, results `~/dreams/runs/cross_person/`.

## Log
- 29 Dec 2026, 19:35: protocol written before any code (sha256 of the first version starts with 0bd5a479). 19:37: number of posterior channels corrected from 38 to 35 (32 of "posterior 32" + Pz, P9, P10).
- 19:36-19:38: control 1 for the linear models (jobs 1079, 1080). First run failed: the GPU sums video means in a random order, so two runs differ in the last bits even without noise. With deterministic sums every fitted array is bit-identical (4 splits, with and without eye removal). Now set for all code.
- 19:40: order of work clarified: the settings are chosen on true pairs of the *other* people first (no score of the new person is computed there), then broken pairs with those settings, then the true pairs. Linear choice of settings started.
- 20:01: settings of the linear models chosen (job 1082, scores of the pseudo-new people only). Mean best rank, own data / own + others: 10 min 0.579 / 0.675, 30 min 0.647 / 0.698, 60 min 0.693 / 0.721, 120 min 0.724 / 0.741, all 0.750 / 0.763; 0 min 0.614. These are maxima over the grid on other people, not results. Always emphasis on posterior channels; w 0.3-1.
  w = 1, the upper end of the grid, is often chosen at 10 minutes: the grid is not extended (w = 1 already means that the others outweigh the new person 38 to 1).
- 20:04: control 1 for the networks passed (job 1086): with noise in place of the held-out videos the inputs and even the trained weights are bit-identical (2 splits).
- 20:06: the first run of the choice for the networks (job 1087) was stopped after two minutes for speed, no score had been printed. Averaging of trials rewritten (same mean, fewer reads).
- 20:06: detail fixed before any network score: the length of the pre-training is the one with the best mean, over 104/626/2504 trials, of the best adaptation; one length per (P, f). PAIR as third group: weights 0.001, 0.01, 0.1, 1 (four instead of six, for time).
- 20:08-20:13, linear models (job 1093): broken pairs c 0.4955-0.5012, d 0.4914-0.4965 over the amounts (3 draws, one permutation for all six people, so all amounts share the same luck); before the onset at chance (0.483-0.510 in single people). Control 2 and 3 passed.
  Added: control 2 repeated with 20 permutations to know mean and spread of chance (`broken_many`). Jobs queued: 1095 (all linear and PAIR runs), 1096 (choice for the networks, then their controls, then true pairs).

## Amendment 1, 29 Dec 2026, 20:20, before any score of a new person was read
Seen: the choice of settings for the control "eye signals alone" (other people as pseudo-new, job 1093). **Eye signals transfer between people**: from the others alone, 0 minutes, they reach about 0.60, against 0.614 of the EEG. So the gain from the others could largely be eye movements (or their traces in the EEG) that are common
to all people who watch the same kind of video. This makes control 6 decisive, and as written it starts only at 60 minutes, because with few trials the eye regression cannot be fitted.
- Added `noeyes_pool`: at every amount, for (c) and (d) alike, the normalised EEG is freed from gaze, pupil, missing samples and gaze speed with two linear regressions (single trials, then video means), fitted for each person on all trials of the 800 videos, without labels. As a practical method this would cost more minutes than declared; it is only a control.
- Rule: the gain (d) - (c) is called a gain in reading **brain signals** at an amount only if it stays above 0 without eyes (same p, Holm over 10, 30, 60, 120 minutes). The part that goes away is reported. The verdict of the primary comparisons does not change: it concerns the usefulness of pre-training, whatever its source.
- Networks: the same check for (a) and (b) at 0, 10, 60 minutes (one draw, three seeds) if time allows.
- 20:24: 20 permutations of the pairing: group mean c 0.500-0.501, d 0.501-0.502 (SD 0.003-0.005), d - c 0.000-0.001 (SD 0.002-0.005): both models at chance. Then the linear true pairs were run once (job 1095). Queued: 1097 (leak checks with eye removal, `noeyes_pool`), 1098 (networks).
- 20:36: linear results of job 1095 read before the networks were run (no setting of the networks depends on them; the code of the networks is fixed). Seen: (c) 0.576, 0.645, 0.697, 0.729 and (d) 0.690, 0.709, 0.728, 0.746 at 10, 30, 60, 120 minutes; (d) at 0 minutes 0.626, and 0.691 (S7) if the scales come from unlabelled EEG of the tested trials.

## Amendment 2, 20:38, exploratory, because of S7
Much of what the first minutes bring may be the normalisation (scale and whitening of the new person) and not the labels. `stats_only`: the calibration trials give only means, scales and whitening, the decoder comes entirely from the others with the settings of 0 minutes. Compared with (d) at every amount. No verdict changes.
- 20:44: PAIR P1 (job 1095; broken pairs read first, at chance: 0.497-0.503, position control at chance). True: own 200 / 400 trials 0.534 / 0.544, own + others 0.575 / 0.579, others alone (0 trials) 0.576; differences +0.041 [0.035, 0.048] and +0.036 [0.029, 0.042], Holm p 0.0004, 20 of 20 people; position control 0.500-0.501.
  Correction in `summarise_pair.py`: AUC with ties counted half (at 50 own trials some classes have no example and a constant prediction); it changes the value at 50 trials by less than 0.001 and nothing else.
- 20:51: PAIR P2 (job 1095): PAIR as third group changes (d) by -0.001 to +0.002 at every amount; PAIR alone gives 0.510. No help.
- 20:52: `verify.py models` (job 1103): the linear models rewritten in numpy, double precision, dual form, give the same ranks video by video as the main code (first 8 of 24 cases read, no difference). Leak check with both kinds of eye removal passed (job 1100).
- Next: job 1100 (`noeyes_pool`, `stats_only`), then 1101 (networks, several hours). Afterwards: `summarise.py`, `summarise_pair.py`, `verify.py numbers`, figure.
- 20:54: `verify.py models` finished: 24 of 24 cases identical, largest difference 4e-8 of rank.
- 20:59 (job 1100): without eye signals (d) - (c) is +0.114, +0.069, +0.038, +0.022 at 10-120 minutes, as large as with them (levels are about 0.02-0.03 lower for both). `stats_only`: 0.672 at 10 minutes (with labels 0.690), 0.684 at 60, 0.687 at 120: at 10 minutes most of the gain over 0 minutes (0.626) is normalisation, not labels.
- 21:00: job 1101 (networks) running.

## Amendment 3, 21:14, networks, after one of 30 rows of the choice of settings (job 1101, stopped), before any score of a new person
Seen in that row: the network from zero does best with the largest number of steps tried (750) at 626 and 2504 trials, so its grid was too short, which would favour pre-training. And the whole programme would take more than the night.
- (a) gets a seventh setting, 2000 steps with normal regularisation, at 626 and 2504 trials (not at 104, where nothing exceeds 0.51). (b) keeps its settings. The change can only help the baseline. The choice starts again from the beginning.
- For time: true pairs with 2 random draws instead of 3 (one at 240 minutes), still three seeds; the controls of the networks (broken pairs, before the onset, wrong lessons, without eyes) on two of the five folds (400 videos per person).
- Training in mixed precision (bfloat16) with the stored input in half precision: same score within the spread between seeds (0.652/0.676/0.674 against 0.661/0.682/0.661 on people 1-2 only, from-zero network), 20 % faster.
- 30 Dec, 00:00: choice for the networks about half done (job 1105, 12 h limit; 1106 waits and only completes what is missing). In the first rows 2000 steps are not better than 750 for the network from zero, so its grid is long enough. Waiting; nothing else changed.

## Outcome, 30 Dec 2026, 07:35 (jobs 1105, 1106 finished; summary 1109, `verify.py numbers` 1110, `extras.py` 1111, `summarise_pair.py` 1112)
- Controls of the networks read first: broken pairs a 0.507/0.499/0.498 (10, 60 min, all), b 0.499/0.504/0.506/0.501 (0, 10, 60 min, all); before the onset a 0.499/0.502, b 0.500/0.499/0.499. Passed (two folds, one draw, one seed). Wrong lessons: b 0.503/0.507/0.573, the level of (a).
- Primary: all eight comparisons "HELPS", Holm p 0.0016 each (the floor of a bootstrap with 10,000 samples), 6 of 6 people. d-c 0.114, 0.064, 0.031, 0.017 (the last "small"); b-a 0.176, 0.168, 0.161, 0.116. Envelope (b against c) 0.120, 0.071, 0.039, 0.024. **Overall by the rule: pre-training helps** [passage about unpublished plans removed].
- Without eyes d-c stays above 0 at the four amounts (0.114, 0.069, 0.038, 0.022): the gain is called a gain in reading brain signals. For the network, same two folds and draw: b-a 0.178 with and 0.120 without eyes at 10 minutes, 0.155 and 0.121 at 60.
- Minutes, (d) against the best from zero: 10 -> 55 [46, 67], 30 -> 78 [65, 95], 60 -> 116 [99, 142], 120 -> 198 [172, 231]. The sentence is allowed at all four. (b): 59 [46, 87], 89 [66, 123], 148 [108, 219], 245 [167, above the last point].
- `verify.py numbers` agrees: same differences, same verdicts, same minutes. Its Holm p are 0.0002-0.0003 because it uses a normal approximation instead of the floor of the bootstrap.
- Added after the results, descriptive only: `extras.py` (right video among the first 5 of 200; network gain with and without eyes on the same folds).
- Deviations: amendments 1-3 above. Network controls on two of five folds. Nothing in the primary analysis was changed after seeing a score of a new person from the networks.
