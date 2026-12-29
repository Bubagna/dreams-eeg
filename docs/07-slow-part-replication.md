# 7. The slow part of the signal, in four new people

*27 and 28 December 2026, subjects 3 to 6*

**In short. The effect repeats.** From the EEG between 1.0 and 2.9 seconds, with the slow part kept, the right video is recognised a little better than by chance in all four new people: 0.583, 0.571, 0.627 and 0.539, mean 0.580 (chance 0.5). The rule was fixed before we opened the data. The effect is small, and **we could not decide whether it is a signal of its own or only the end of the response to the appearance of the video.**

## The question

On [page 6](06-meaning-or-simple-features.md) we found a small effect after looking at the results. An effect found in this way can be luck. Is it still there in people that we have never analysed?

## Why it matters

A signal that lasts while a person watches would be more useful for imagination and dreams than the short response to a video that appears.

## The data

EEG Moments, subjects 3, 4, 5 and 6, with the 1000 training videos. We removed the trials of the 102 test videos when we converted the files, so these people can still be used for an independent test later.

## The method

The same linear model with the same settings as before. We take the EEG from 1.0 to 2.9 seconds and remove what gaze and pupil predict. We keep the slow part.

The rule written in advance was this. The effect is "replicated" if the mean of the group is above chance, if at least three of the four people succeed after the correction for four tests, if no control fails, and if the group succeeds also without subject 3, whose eye recordings are poor.

## The results

![Replication](figures/slow_part_replication.png)

*Left: main measure for each person (mean rank, 0.5 = chance). Orange: subjects 1 and 2, where the effect was found. Blue: subjects 3 to 6, the replication, with the mean of the four and the mean without subject 3. Right: averages of the groups. From top to bottom: what is left after removing nothing, what the first second predicts, the slow part, the eyes in a nonlinear way, the channels near the eyes; simulated tail of the first second in two versions (strong and weak first second); controls (EEG before the video, EEG of the previous trial, only the position in the session, simulated leak of the filters, only gaze and pupil); categories people and animals, as area under the ROC curve.*

| Person | Mean rank | p, corrected |
|---|---|---|
| Subject 3 | 0.583 [0.567, 0.599] | 0.004 |
| Subject 4 | 0.571 [0.555, 0.587] | 0.004 |
| Subject 5 | 0.627 [0.611, 0.642] | 0.004 |
| Subject 6 | 0.539 [0.523, 0.554] | 0.004 |
| Mean | 0.580 [0.572, 0.588] | |

For comparison, the first second gives 0.705 in the same people.

Secondary measures, also fixed in advance: the effect is mostly at the back of the head (0.571 with 18 occipital channels). Videos with people and with animals can be separated a little (area 0.577 and 0.588), less than in subjects 1 and 2. If we remove the slow part, the result goes back to chance (0.504).

**A signal of its own, or a tail?** The response to the appearance of the video may simply fade slowly. When we remove what the first second predicts, 0.532 is left. This seems to speak for a signal of its own. But the removal is never perfect, so we built an artificial signal that is only a tail and treated it in the same way. One version leaves 0.507 and the other leaves 0.540, and the real value lies between them. We had written that the real value must be above both, so the answer is "not decided".

## Controls

All passed in every person and in the group.

- EEG before the video: 0.499. EEG of the previous trial, a control for slow drifts: 0.503.
- Only the position in the session: 0.513, compatible with chance. Simulated leak of the filters: 0.499.
- Eyes: gaze and pupil alone give 0.563, so they do carry information. Removing them also with a nonlinear model leaves 0.580, and removing the channels near the eyes leaves 0.577.
- The same numbers of subjects 1 and 2 were first reproduced with the new code.

## What this does not show

- It does not separate the meaning of the video from its brightness, contrast or sound. The videos are needed for this.
- It says nothing about imagination or dreams.
- Four people are few. An interval that treats them as a sample of all people goes from 0.522 to 0.638.

**For a new recording**, this suggests not to remove the slow part automatically, to use a very low high-pass filter, and to show clips longer than three seconds, so that a tail and a lasting signal can be separated.

## Mistakes and corrections

- The first simulation of the tail was not realistic, because its first second was much weaker than in the real data. We changed it three times, and all the changes are in the protocol with the date. They were made before we saw the results of subjects 3 to 6.
- Subject 6 has two noisy channels. The check that replaces them was added before the results.

## Code and rerun

- Protocol: [`notes/eeg_moments_slow_replication_protocol_2026-12-27.md`](../notes/eeg_moments_slow_replication_protocol_2026-12-27.md).
- Code and results: [`eeg_moments/slow_replication/`](../eeg_moments/slow_replication).
- Order: `prepare_train.py`, `check_rep.py leak`, `check_rep.py reproduce`, `run_rep.py SUBJECT OUT_DIR dry`, `run_rep.py SUBJECT OUT_DIR`, `tail_rep.py SUBJECT DIR`, `summarise_rep.py`, `verify_rep.py`, `figure_rep.py`.
