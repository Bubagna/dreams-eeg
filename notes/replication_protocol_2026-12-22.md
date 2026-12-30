# Two replications, protocol written before any result (22 Dec 2026, 23:20)

Nothing is tuned. Code, settings, electrodes and seeds are those of the first analyses. Written while both downloads were running.

## 1. Shot cuts, subject 6 (raw EEG, S09E01-08; S09E09-10 are not unpacked)
- Cleaning `raw_clean200.py`, cuts `find_cuts.py` (2618), start of the film = `videoStartTime` of the log if within 0.5 s of 1.8 s, else 1.80 s.
  All eight log values are between 1.70 and 1.99 s.
- **Validity.** Audio check of `check_raw_audio.py` on season 9 (0.3-8 Hz, alpha 0.1): pooled z at 1.2-2.0 s above 5 and the right video first
  of 28 in at least 6 of 8 episodes. If it fails, the cut results are reported but not interpreted.
- **Test 1, main measure.** Response power that repeats across episodes, six occipital electrodes, 50-350 ms, 1-20 Hz, circular shifts, one-sided,
  exactly the primary test of `cut_plan.py`, on subject 6 alone. Subjects 1 and 2 gave p 0.61.
  p < 0.05 would be a visual response that the first two subjects did not show. p >= 0.05 repeats the negative result.
- **Test 2, the only confirmation of the exploratory hint.** Decoder of `cut_response4.py`, sound removed, 0.5-8 Hz, posterior half (y < 0), lag 0,
  null = cuts moved over the whole episode in 1 s steps, one-sided, fitted and tested inside subject 6. Subjects 1 and 2: r 0.0124.
  **Confirmed only if p < 0.05 with r > 0.** Even then eye movements are not excluded. Otherwise the hint is dropped.
- Supporting, not decisive: the test between quarters of the same episode (immune to start errors), the envelope decoder on the same electrodes
  (positive control, expected p < 0.05), noise figures.
- **Sensitivity.** Artificial responses for test 1 (as before, 20 draws of the start error) and for test 2; for test 2 also the r that would be
  detected 80 % of the time, (1.64 + 0.84) x null sd.

## 2. EEG encoder, subject 2
- Same released files as subject 1 (`sub-0002/EEG_preprocessed_data.tar`), same preparation, `frozen.json` copied unchanged from `runs/encoder_final`.
  Train S09E01-08, test S09E09-10, seeds 0-4. If the released file is not verified by 02:30, the raw EEG with only the scanner artefact removed is
  used instead; that would be written here before the test. One of the two, never both.
- **Delay, estimated for subject 2 on the released EEG** with the audio check used for subject 1. Valid if pooled z at 1.2-2.0 s is above 5 and the
  right video is first of 28 in at least 6 of 8 training episodes. Start = `videoStartTime`, except S09E02: the log says 4.49 s, the raw EEG about
  1.6 s, so 1.80 s is used as in the cut analysis. If the released EEG contradicts this (peak more than 0.5 s away), training stops.
  Test episodes: one fixed audio check, no tuning.
- **Main measure.** Mean percentile rank among the 269 clips of the same episode, 5-seed ensemble, circular shift test, one-sided.
- **Success** (rule in `frozen.json`): p < 0.05 and lower end of the 95 % interval above both the position-matched rank and the pairs-shuffled model.
  Anything else repeats the negative result of subject 1 (0.510, p 0.28), provided that the audio control is significant (p < 0.05).
  If the audio control fails, the result is not interpretable.
- The rank from the position in the episode alone (0.576) depends only on the videos and is reported next to it.
- **Smallest effect.** 0.5 + (1.64 + 0.84) x null sd, for each subject and combined.
- **Combined estimate, subjects 1 and 2.** Mean of the two ranks clip by clip. Null: the same circular shift for both subjects, because they saw the same
  videos. Interval: bootstrap of 80 s blocks, same blocks for both. This is descriptive for subject 1, whose test was already seen.
- The test episodes of subject 2 are evaluated once. A technical failure after the evaluation is rerun only with identical settings and is reported.

## Computing
CineSync has priority on the GPU. If no gap opens early enough (decided at 05:00), the encoder is trained on the CPU with the same code and seeds; random
numbers then differ from those of the GPU. This would be stated.

## Amendment, 23 Dec 2026, 00:00, before any training or evaluation on subject 2
(The results of subject 6 were known at this point. No encoder had been trained on subject 2.)
- The released file of sub-0002 has the right checksum but **fails the audio check**: pooled z 2.2 at 1.2-2.0 s, right video first in 1 of 8 episodes. The same code
  on the released file of subject 1 gives 8.9 and 7 of 8. The segments are not consecutive in time: large jumps at the 0.8 s borders, and only the
  last part of S09E09 follows the raw recording in order, 372 s late. The released file is therefore not used.
- The fallback already named above is used: **raw EEG of subject 2, only the scanner artefact removed** (average of 31 volumes), time zero = first
  marker, then exactly the same steps as for subject 1. It becomes the only EEG on which the encoder of subject 2 is trained and tested.
- Validity rule, delays, frozen configuration, main measure and success rule do not change. The rule "training stops" applies to the raw EEG too.
- Difference from subject 1, whose EEG was the released one: the first cleaning. It is measured on two training episodes of subject 1.

## Note, 30 Dec 2026
Both replications used wrong times for the pictures: video clip i starts at i x 95 x 1001 / 24000 s of film and not at 4 x i s, so the pictures are up to 10 s behind the EEG
at the end of an episode (`docs/01-cinebrain-data-check.md`). The cut times of part 1 and the pairs of part 2 are therefore wrong, and the results are not valid evidence about
the pictures. The checks with the sound are not touched. The "test between quarters" of part 1 is not immune to this error, because it grows during the episode.
