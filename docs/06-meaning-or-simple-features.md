# 6. Meaning or simple features, and what is left after the first second

*24 and 25 December 2026, subjects 1 and 2*

**In short.** We asked two questions and got no clear answer to the first and a negative answer to the second. (A) Removing the motion of the video from the targets changes nothing, but the published measure of motion explains only 0.03 % of the descriptions, so the question was almost not tested. (B) After the first second, the two measures that we had fixed in advance are at chance (0.508 and 0.482 for the video, 0.506 and 0.500 for the category). A small effect in the slow part of the signal appeared only in an exploratory analysis, and it is the subject of [page 7](07-slow-part-replication.md).

## The question

- **A.** The model of [page 5](05-eeg-moments-recognising-the-video.md) recognises the video. Does it use the content, or simple features such as motion?
- **B.** The strongest response comes when the video appears. Is there still information about the content afterwards, from 1.0 to 2.9 seconds?

## Why it matters

In a dream nothing appears suddenly on a screen. If all that we can decode is the response to the appearance of a picture, the method cannot be carried over to imagination and dreams.

## The data

EEG Moments, subjects 1 and 2, with the 1000 training videos and written descriptions as targets. Every video was tested in turn with cross-validation in five groups, so there are 200 candidates each time. Chance is 0.5.

## The method

**For A** we predict the description from the published motion data, subtract this prediction from the target, and repeat the decoding with what is left.

**For B** we use only the EEG from 1.0 to 2.9 seconds and clean it in two ways:

- We remove what gaze and pupil predict.
- We remove a parabola from every trial and channel, which takes away the slow part of the signal. The reason is that the filter used on the published data can carry a small and very slow trace of the first response into the rest of the trial.

We measure the rank of the right video, and also how well seven categories can be recognised (person, child, animal, vehicle, food, indoor scene, nature).

## The results

![Recognition over time](figures/eeg_moments_over_time.png)

*Left subject 1, right subject 2. Horizontal axis: seconds from the start of the video. Vertical axis: mean rank with windows of 0.25 seconds. Blue: EEG; green: EEG without the part predicted by the eyes; orange: only gaze and pupil. The grey area is the period from 1.0 to 2.9 seconds, and the vertical line is the end of the video. The slow part of the signal is kept in this figure.*

| Measure fixed in advance | Subject 1 | Subject 2 | Verdict |
|---|---|---|---|
| A: first second, motion removed | 0.739, p 0.006 | 0.757, p 0.006 | Unchanged, but weak evidence (see below) |
| B1: which video, 1.0 to 2.9 s | 0.508, p 0.27 | 0.482, p 0.93 | Not seen |
| B2: which category, 1.0 to 2.9 s | 0.506, p 0.34 | 0.500, p 0.48 | Not seen |

For A the p values are corrected for six tests.

![Without motion](figures/eeg_moments_without_motion.png)

*Horizontal axis: mean rank. Upper group, first second: complete descriptions, descriptions without the part predicted by motion, motion removed also from the EEG. Second group, 1.0 to 2.9 seconds without eyes and without the slow part. Third group: only 20 candidates, chosen as the most similar in motion, at random, or as the most similar in the description. Last row: from motion to the description, without EEG.*

**A is almost not tested.** The published motion data say how motion changes within the three seconds, and not how much motion there is. They explain 0.03 % of the descriptions, so removing them removes nearly nothing.

**B, exploratory.** After seeing that the main measures were at chance, we looked at the version without the parabola.

![After one second](figures/eeg_moments_after_one_second.png)

*Left: which video (mean rank). From top to bottom: without the parabola (main measure), with the slow part, only the mean level, without the mean level, with the slow part minus what the first second predicts; then only gaze and pupil, EEG before the video, and simulated leak of the filter. Right: which category (area under the ROC curve), for the main measure and then with the slow part, for the seven categories: people, children, animals, vehicles, food, indoor, nature. Only the first row of each side was fixed in advance.*

With the slow part the rank is 0.559 and 0.579. It is almost a constant level during the whole period, it is mostly at the back of the head, and it separates videos with people (0.61 and 0.66) and with animals (0.60 and 0.68). Because we found it after the fact, it needed new data.

## Controls

- The EEG before the video is at chance. The simulated leak of the filter is at chance too, so the filter does not explain the slow effect.
- Replacing the test data with noise does not change the trained model, so there is no leak from the test to the training.
- To check that the subtraction in A works, we subtracted the automatic descriptions from the human ones: only 21 % of the effect was left. So the method does remove what it is given.
- The late EEG does distinguish single videos between two sessions (0.78 and 0.70 among 250), but our linear model does not connect this part to the descriptions. The value for subject 2 comes from the protocol.

## What this does not show

- It does not show that nothing is left after the first second. Effects under about 0.53 would not have been seen.
- It does not separate meaning from simple features. Real motion, colour, brightness and sound can only be measured from the videos, and we do not have them.
- It says nothing about imagination.

## Mistakes and corrections

- The parabola protected against a leak that turned out to be tiny (about 0.02 microvolts), and it removed the part of the signal with the information. The main measures still count as failed, because they had been fixed in advance.
- The group of temporal electrodes had only 16 different channels instead of 18.
- The program that checks the numbers stopped once because of a limit on rounding that was too strict. We widened it, and no number changed.

## Code and rerun

- Protocol: [`notes/eeg_moments_semantic_protocol_2026-12-24.md`](../notes/eeg_moments_semantic_protocol_2026-12-24.md).
- Code and results: [`eeg_moments/semantic/`](../eeg_moments/semantic).
- Order: `check_leak.py`, `run.py SUBJECT OUT_DIR dry` (mixed labels), `run.py SUBJECT OUT_DIR`, `explore.py`, `summarise.py RUN_DIR`, `followup.py`, `testset.py`, `verify.py RUN_DIR`, `figures.py`. The files prepared on [page 5](05-eeg-moments-recognising-the-video.md) are needed.
- Two kinds of result files are not in the repository because of their size, `explore.npz` and `testset_scores.npz`. The programs create them again.
