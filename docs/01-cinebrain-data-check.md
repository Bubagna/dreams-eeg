# 1. Checking the CineBrain files before using them

*22 and 23 December 2026*

**In short.** Before training anything on the public CineBrain dataset, we checked that the EEG and the videos match in time. In the version that we downloaded on 22 December 2026, Season 9 of subject 1 matches after a correction of about 1.7 seconds. For Season 7 we found no match, in the two subjects we checked. The EEG files of subjects 2 and 5 were not in the right order in time, and the fMRI file of subject 1 was a copy of the one of subject 5.

> **The authors published corrected files on 23 December 2026**, one day after our download (the title of the change is "Correct CineBrain EEG and ECG timing and sub-0001 fMRI, and organize files by run"). Everything on this page is about the earlier version, commit `bb3afbd08c` of the dataset on Hugging Face. We have not checked the corrected files, and none of our CineBrain experiments has been repeated with them. If you start now, use the new version.

## The question

Does each piece of EEG in the files belong to the video clip that it is paired with?

## Why it matters

A model learns from pairs of EEG and video. If the pairs are wrong, it cannot learn, and the failure looks exactly like "the EEG does not contain the information". The check has to come first.

## The data

CineBrain (Gao et al., [arXiv 2503.06940](https://arxiv.org/abs/2503.06940)) has six people who watched 20 episodes of a TV series inside an MRI scanner, about six hours each. EEG (64 electrodes, 1000 samples per second), fMRI and heart signal were recorded together. The films are divided in clips of 4 seconds, and the brain signals in segments of 0.8 seconds, so one clip has five segments.

![One clip of CineBrain](figures/cinebrain_one_clip.png)

*Our own drawing of one example: a clip of 4 seconds has 33 video frames, 64 EEG channels with 4000 samples each, and 5 fMRI volumes.*

![How the episodes are divided](figures/cinebrain_split.png)

*Each square is an episode. Subjects 1, 2 and 6 saw Seasons 7 and 9, and subjects 3, 4 and 5 saw Seasons 7 and 11. The dataset uses the first 18 episodes for training (4860 clips) and the last 2 for the test (540 clips).*

We used the released EEG of subjects 1, 2 and 5, the released fMRI, and the raw EEG of subjects 1 and 2 that the authors publish on ModelScope.

## The method

The loudness of the sound leaves a small, well known trace in the EEG. We used this trace as a clock.

1. A linear model learns to predict the loudness of the sound from the EEG, on other episodes.
2. We apply it to one episode and compare the predicted loudness with the true one, shifted by many possible delays.
3. If the pairing is right, there is one delay with a clear peak. We also compare with the sound of the other videos: the right video must come first.

The strength of the peak is given as a z score, which says how many standard deviations it is above the values obtained with wrong pairings. A z of 2 is nothing special when many delays are tried, and a z of 8 is very clear.

For the order of the segments there is a simpler test. The EEG is continuous, so the end of one segment must join the beginning of the next one without a jump.

## The results

| File (version of 22 December 2026) | What we saw | How sure |
|---|---|---|
| EEG of subject 1, Season 9 | It matches the videos. The EEG starts about 1.7 seconds before the video (z 8.9 in the released file, right video first in 7 of 8 training episodes; z 12.5 and 8 of 8 in the raw file). | Verified |
| EEG of subject 1, Season 7 | No match with the videos, and neither in the raw file (z 1.6). | Verified that we find no match; the cause is unknown |
| EEG of subject 2, Season 7, raw file | No match (z 1.9), while Season 9 works in the same file (z 7.4). | Same as above |
| EEG of subject 2, Season 9, released file | The segments are not in time order. In 5 % of the cases the next segment continues the previous one, against 99.7 % for subject 1. In the parts that we compared with the raw recording, the file covers about the first half of the episode and every moment appears about twice. | Order verified; compared with the raw file only in parts of three episodes |
| EEG of subject 5, released file | The same sign: in 3.7 % of the cases the next segment continues the previous one, and most often the continuation is two segments later. | Order verified; the same cause as for subject 2 is probable, but we had no raw file to check |
| fMRI stored as subject 1 | It is equal to the one of subject 5 in 80 random volumes out of 80, and it follows the Season 11 episodes that subject 5 saw. So it very probably belongs to subject 5. The identity of the two files had already been reported publicly by another user. | Identity verified on a sample; the owner is very probable |
| EEG of subjects 3, 4 and 6, released files | Not checked. | |

So the EEG that we could verify for training was 2.4 hours for each subject, and not the 5.4 hours of the full training set.

## Controls

- In Season 9 the same method finds the right video, so it works, and the failure on Season 7 is not a general failure of the method.
- For Season 7 we also tried other orders of the episodes, other delays, and a clock that runs at a slightly different speed. Only episode S07E07 shows a common delay of about 3 seconds in the two subjects. Episode S07E08 has a weak sign.
- The two test episodes had a single fixed check without any adjustment, and the right video was first out of 30 in both (z 3.2 and 3.5).

## What this does not show

- It does not say why Season 7 does not match. The cause may be in the clips, in the sound or in the times, and we could not tell which.
- It says nothing about the corrected version of 23 December 2026.
- It does not say how the problem affected other people's results.

## How we corrected the times

The delay of about 1.7 seconds is written in the log files that come with the dataset (`videoStartTime`), with one value for each episode, and we apply that value. For one episode of subject 2 the log says 4.49 seconds while the EEG says about 1.6, so there we used 1.80 seconds.

## Code and rerun

- Code: `check_*.py`, `raw_*.py`, `audio_*.py` and `diag_sub02_*.py` in [`scripts/`](../scripts), with the matching files in [`jobs/`](../jobs).
- Notes: [`notes/subject2_season7_plan.md`](../notes/subject2_season7_plan.md) has the hypotheses on Season 7 written before the check, and [`notes/cinebrain_sub01_README.md`](../notes/cinebrain_sub01_README.md) describes the prepared data.
- The scripts expect the old layout of the files (one archive per subject). To repeat this check, download commit `bb3afbd08c`. To use the corrected files, the code that reads them must be changed.
- Order: `stack_eeg.py`, `check_alignment.py`, `raw_inventory.py`, `raw_clean.py`, `raw_match.py`, `check_raw_audio.py`, `check_segment_order.py`, `check_fmri_order.py`.
- The logs with these numbers are on our server and are not in this repository.
