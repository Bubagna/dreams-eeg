# 1. Checking the CineBrain files before using them

*22 and 23 December 2026; corrected files checked on 30 December 2026*

**In short.** We checked if the EEG of the public CineBrain dataset matches the videos in time, and **we made a mistake that we found only on 30 December 2026**. We had checked the times only with the sound. The pictures follow a different clock: each video clip starts 95 film frames (3.96 seconds) after the one before, while the sound and the EEG advance by 4 seconds. So the pictures fall behind the EEG, by 4 seconds after about 7 minutes and by about 10 seconds at the end of an episode. The pairs of EEG and picture that we used in [page 2](02-cinebrain-encoder.md) and the times of the cuts in [page 3](03-cinebrain-shot-cuts.md) were wrong for most of every episode.

With the sound, the EEG of subject 1 in the corrected files matches Season 9 at the time written in the logs. Season 7 does not match at that time. In most of its episodes the EEG seems to be late by 0.9 to 2.2 seconds, with a different value for each episode, and we could prove this one by one only for five episodes out of ten.

> **There are two versions of the files.** The authors published corrected files on 23 December 2026, one day after our download (the title of the change is "Correct CineBrain EEG and ECG timing and sub-0001 fMRI, and organize files by run"). The first part of this page is about the corrected files, commit `9e2aa0fdf6` of the dataset on Hugging Face, of which we checked only subject 1. The second part is about the earlier version, commit `bb3afbd08c`, which we used for the experiments of pages 2, 3 and 4. If you start now, use the new version. **The video clips are the same files in both versions, so the clock of the pictures must be corrected in both.**

## The question

Does each piece of EEG in the files belong to the video clip that it is paired with?

## Why it matters

A model learns from pairs of EEG and video. If the pairs are wrong, it cannot learn, and the failure looks exactly like "the EEG does not contain the information". The check has to come first.

## The data

CineBrain (Gao et al., [arXiv 2503.06940](https://arxiv.org/abs/2503.06940)) has six people who watched 20 episodes of a TV series inside an MRI scanner, about six hours each. EEG (64 electrodes, 1000 samples per second), fMRI and heart signal were recorded together. The films are divided in clips of 4 seconds, and the brain signals in segments of 0.8 seconds, so one clip has five segments.

![One clip of CineBrain](figures/cinebrain_one_clip.png)

*Our own drawing of one example, with the words in Italian: a clip of 4 seconds has 33 video frames, 64 EEG channels with 4000 samples each, and 5 fMRI volumes. The drawing shows the description of the dataset. In reality the next video clip starts after 3.96 seconds and not after 4, as explained below.*

![How the episodes are divided](figures/cinebrain_split.png)

*Each square is an episode. Subjects 1, 2 and 6 saw Seasons 7 and 9, and subjects 3, 4 and 5 saw Seasons 7 and 11. The dataset uses the first 18 episodes for training (4860 clips) and the last 2 for the test (540 clips).*

From the corrected version we used the EEG of subject 1, the sound, the video clips and the logs. From the earlier version we used the released EEG of subjects 1, 2 and 5 and the released fMRI. We also used the raw EEG of subjects 1 and 2 that the authors publish on ModelScope.

## The method

The loudness of the sound leaves a small, well known trace in the EEG. We used this trace as a clock.

1. A linear model learns to predict the loudness of the sound from the EEG, on other episodes.
2. We apply it to one episode and compare the predicted loudness with the true one, shifted by many possible delays.
3. If the pairing is right, there is one delay with a clear peak. We also compare with the sound of the other videos: the right video must come first.

The strength of the peak is given as a z score, which says how many standard deviations it is above the values obtained with wrong pairings. A z of 2 is nothing special when many delays are tried, and a z of 8 is very clear.

For the order of the segments there is a simpler test. The EEG is continuous, so the end of one segment must join the beginning of the next one without a jump.

This method uses only the sound. It says nothing about the pictures, and this is the reason why we missed the error for a week.

For the clock of the pictures we used no EEG. When people move or the picture changes, the sound often changes too. A linear model predicts the loudness from the motion in the picture, on other episodes. We repeat this while we assume that each clip starts 92, 92.25, 92.5 and so on up to 100 film frames after the one before. Only the right step can keep picture and sound together for a whole episode.

## The results in the corrected files

### The pictures follow a different clock

![The clock of the video clips](figures/cinebrain_picture_clock.png)

*Left: agreement between the motion in the pictures and the loudness of the sound in Season 9 (vertical axis, z), for each possible number of film frames from one clip to the next (horizontal axis). There is a peak only at 95 frames. Right: how late the pictures are (vertical axis, seconds) when one clip is paired with every 4 seconds of EEG, against the minute of the episode. The line is computed from the 95 frames. The orange points are measured on the opening song of the ten episodes of Season 9.*

- With 95 frames per clip the pictures and the sound of Season 9 agree without any delay (z 19.8, right episode first in 10 of 10). With 96 frames, which is 4 seconds and what the description of the dataset implies, there is nothing (z 1.8 near zero delay).
- With this clock, pictures and sound agree within 0.125 seconds in all the 30 episodes of the three seasons.
- We first saw the error in the opening titles, which have the same song and the same pictures in every episode. A second program found it again there: in Season 9 the times on our old picture clock grow 1.00947 times as fast as the times of the sound, and 95 frames per clip predict 1.00952.

The film has 24000/1001 frames per second, so 95 frames last 3.9623 seconds. After about 7 minutes the pictures are one whole clip late. From there to the end, which is about 11 minutes out of 18, a clip and the 4 seconds of EEG with the same number have no moment in common.

**We measured this clock on sound and pictures. The consequence for the EEG is deduced**: the EEG follows the sound, the pictures do not, so the pictures do not follow the EEG either. We have not tested yet that the corrected pictures match the EEG.

### The EEG against the sound

![EEG against sound in the corrected files](figures/cinebrain_new_files.png)

*Left: corrected files of subject 1. For each episode, the strength of the match with the sound of the right episode at the time written in the logs (blue) and the best among the wrong episodes (grey). In S09E02 the two are almost equal, and the grey point is hidden. Right: raw EEG of subject 1 (blue) and subject 2 (orange), with the delay that gives the best match with the sound in a range of 15 seconds. Empty circles are weak peaks that a wrong episode could give too.*

| Season, subject 1 | What we saw | How sure |
|---|---|---|
| Season 9 | It matches the sound at the logged time (z 8.7, right episode first in 6 of the 8 training episodes, and in both test episodes). The correction of 1.7 seconds is no longer needed. | Verified, with the rule fixed before |
| Season 7 | No match at the logged time (z 2.4, right episode first in 1 of 10). In eight episodes the best match with the sound of the right episode comes when the EEG is taken 0.9 to 2.2 seconds later, with a different delay for each episode. | The delays were found in subject 1 by exploring. Read in subject 2 at the same values they give z 6.2, p 0.00005. A second program gives z 3.3, p 0.001 with the same settings, and only p 0.028 in its first run, which looked at a shorter piece of EEG around each moment |

The delays of Season 7 are proved one by one only for five episodes, with the two people together: 1.1 seconds for E01, 1.1 for E02, 1.9 for E04, 1.5 for E07 and 1.6 for E08. For E03, E05 and E09 the delay is probable but not proved alone. For E10 the best value is zero, also not proved alone, and for E06 we found nothing. **We do not know the cause.** Sound and pictures agree with each other in Season 7, so both are displaced with respect to the EEG.

By the letter of the rules that we had fixed, the verdict for Season 7 at the logged time is "undecided", because some isolated peaks appeared at other delays. The delays came from analyses that we added after seeing the first results, with one confirmation on the second person.

**Hours that can be used for training:** 2.4 hours of Season 9, and about 3.9 hours with the five proved episodes of Season 7, out of 5.4.

## How to correct the times

In the corrected EEG files, video clip number `i` of an episode (counting from 0) starts at this moment, in seconds:

```
i * 95 * 1001 / 24000 + delay of the episode
```

The delay is 0 for Season 9 and the value above for the proved episodes of Season 7. The sound clips start at `i * 4 + delay of the episode`.

In the earlier files, and in the raw EEG, the start of the film must be added too. It is written in the logs (`videoStartTime`), it is about 1.7 seconds, and it has one value for each episode. For one episode of subject 2 the log says 4.49 seconds while the EEG says about 1.6, so there we used 1.80 seconds.

## The results in the earlier files

These results were obtained with the sound, or with the EEG and the fMRI alone. So the wrong clock of the pictures does not touch them.

| File (version of 22 December 2026) | What we saw | How sure |
|---|---|---|
| EEG of subject 1, Season 9 | It matches the sound of the videos. The EEG starts about 1.7 seconds before the video (z 8.9 in the released file, right video first in 7 of 8 training episodes; z 12.5 and 8 of 8 in the raw file). | Verified |
| EEG of subject 1, Season 7 | No match at the expected time, and neither in the raw file (z 1.6). | Explained in part on 30 December: the EEG is late by a different time in each episode |
| EEG of subject 2, Season 7, raw file | No match (z 1.9), while Season 9 works in the same file (z 7.4). | Same as above |
| EEG of subject 2, Season 9, released file | The segments are not in time order. In 5 % of the cases the next segment continues the previous one, against 99.7 % for subject 1. In the parts that we compared with the raw recording, the file covers about the first half of the episode and every moment appears about twice. | Order verified; compared with the raw file only in parts of three episodes |
| EEG of subject 5, released file | The same sign: in 3.7 % of the cases the next segment continues the previous one, and most often the continuation is two segments later. | Order verified; the same cause as for subject 2 is probable, but we had no raw file to check |
| fMRI stored as subject 1 | It is equal to the one of subject 5 in 80 random volumes out of 80, and it follows the Season 11 episodes that subject 5 saw. So it very probably belongs to subject 5. The identity of the two files had already been reported publicly by another user. | Identity verified on a sample; the owner is very probable |
| EEG of subjects 3, 4 and 6, released files | Not checked. | |

So the EEG that we could verify with the sound for training was 2.4 hours for each subject, and not the 5.4 hours of the full training set.

## Controls

- In Season 9 the same method finds the right video, so it works, and the failure on Season 7 is not a general failure of the method.
- For Season 7 we also tried other orders of the episodes, other delays, and a clock that runs at a slightly different speed. In the earlier files only episode S07E07 showed a common delay in the two subjects, of about 3 seconds from the start of the scanner. This agrees with the new result, which is about 1.7 seconds for the start of the film plus 1.5 seconds of delay.
- The two test episodes had a single fixed check without any adjustment, and the right video was first out of 30 in both (z 3.2 and 3.5 in the earlier files, 3.8 and 3.6 in the corrected ones).
- In the corrected files, when the EEG is moved by 60 seconds the match at the logged time disappears.
- The 8100 video clips of the corrected version are identical, file by file, to the ones that we had used.

## What this does not show

- It does not show that a model can find the clip from the EEG when the pairs are right. We tested this later, on [page 11](11-cinebrain-right-clock.md), and it is undecided. The same page confirms the clock of the pictures with the EEG, because the response to the cuts appears only at 95 frames per clip.
- It does not say why the EEG of Season 7 is late.
- In the corrected files we checked only subject 1. We did not check the corrected fMRI, nor the EEG of the other people.
- It does not say how the clock of the pictures affected other people's results. We do not know how the authors paired clips and brain signals when they trained their models.

## Mistakes and corrections

- **We checked the times only with the sound, and we took for granted that the pictures followed the same clock.** The description of the dataset says that clip `i` goes with the segments from `5i` to `5i+4`, and we used that rule without testing it on the pictures.
- There had been a sign. On 22 December we compared the pictures with the sound and found no agreement, not even in Season 9. We wrote that the test was not informative and went on (see the [notes of that day](../notes/subject2_season7_plan.md)). With the wrong clock this is what one would expect.
- We found the error by chance, while we looked for the cause of the delays of Season 7.
- In the first version of this page we wrote that Season 7 had no match, that the cause was unknown, and that we had not checked the corrected files.

## Code and rerun

- **Corrected files**: code in [`cinebrain_v2/`](../cinebrain_v2), results in [`cinebrain_v2/results/`](../cinebrain_v2/results), protocol with its outcome in [`notes/cinebrain_new_files_protocol_2026-12-30.md`](../notes/cinebrain_new_files_protocol_2026-12-30.md).
- Order for the corrected files: `download_eeg.py`, `audio_env.py`, `file_checks.py`, `align.py new` and `align.py old` (the words say which copy of the sound is used), `explore.py`, `verify.py`, `confirm.py`, `theme.py`, `picture_clock.py`, `verify2.py`, `verify3.py`, `clock_check_titles.py SEASON_INDEX`, and `figures_en.py RESULTS_DIR FIGURE_DIR` for the two figures. These programs also need some intermediate files of the first check: the small grey frames of the clips, made by `visual_features.py`, and the raw EEG cleaned by `raw_clean.py`.
- **Earlier files**: code in `check_*.py`, `raw_*.py`, `audio_*.py` and `diag_sub02_*.py` in [`scripts/`](../scripts), with the matching files in [`jobs/`](../jobs).
- Notes: [`notes/subject2_season7_plan.md`](../notes/subject2_season7_plan.md) has the hypotheses on Season 7 written before the check, and [`notes/cinebrain_sub01_README.md`](../notes/cinebrain_sub01_README.md) describes the prepared data.
- The scripts of the first check expect the old layout of the files (one archive per subject). To repeat it, download commit `bb3afbd08c`. The scripts that use the times of the pictures now have a warning in the first line.
- Order for the earlier files: `stack_eeg.py`, `check_alignment.py`, `raw_inventory.py`, `raw_clean.py`, `raw_match.py`, `check_raw_audio.py`, `check_segment_order.py`, `check_fmri_order.py`.
- The logs of the first check are on our server and are not in this repository.
