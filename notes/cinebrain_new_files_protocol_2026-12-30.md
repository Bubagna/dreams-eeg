# CineBrain, corrected files of 23 December 2026: does the EEG of subject 1 match the videos?

Written on 30 December 2026, before downloading or reading any EEG or audio of the new version. The log at the end lists every deviation.

## Question

In the files of commit `9e2aa0fdf6417bcab48f546c33808a8f9757d4da` of `Fudan-fMRI/CineBrain`, does the EEG of `sub-0001` match the films,
for Season 9 (runs 11-20) and for Season 7 (runs 01-10)?

## Known before writing

- Results on the old version (`bb3afbd08c`), in `docs/01-cinebrain-data-check.md`: Season 9 matches at about +1.6 s from the first scanner trigger,
  Season 7 does not match, not even in the raw EEG. The new files are cut from continuous recordings of the same sessions.
- Metadata of the new version: README, file names, sizes, and the behaviour csv of runs 01, 07 and 11. Two things differ from what we used before:
  the csv times (run 01: 1.7634 s, before 1.6873 s), and the audio (Season 9 is now `.dts`; in the audio archive that we used it was `.ac3`).
- So the audio that we used before is not the published one of today, and it is a possible cause of the old failure. This is a hypothesis.

## Data

- EEG: `processed/EEG/sub-0001/run-01..20.npy`, checked against the published sha256.
- Audio: `stimuli/audio/*`, all 30 episodes, checked against the published sha256. Only the 50 Hz loudness envelope is kept, with the same
  formula as `scripts/audio_envelope.py` (mean of the channels, RMS in 20 ms, power 0.6). The downloaded audio is a temporary copy of ours.
- **Primary pairing: new EEG with new audio.** Secondary: new EEG with the old envelope `scratch/audio_env_50hz.npy`.
- Clips per episode: 270; 1350 windows of 0.8 s; T = 54000 samples at 50 Hz.

## File checks (no stimulus)

Shape, dtype, unit, NaN, flat channels. Continuity: border jump over inside step; share of windows whose best successor is the next one.
Old against new: for each run, lag and correlation between the two files, at the beginning, middle and end, and amplitude ratio. Csv times old and new.
Audio old against new: for each episode, correlation of the envelopes at lag 0, best lag, best matching episode.

## Alignment measure

Same settings as the final version of the old check, nothing tuned here: EEG to 50 Hz, 0.3-8 Hz, median reference, removal of the part locked to
the 0.8 s scanner period, robust scaling and clipping at 4; ridge decoder of the envelope from 64 channels x 26 lags (0-500 ms), alpha 0.1.
The decoder is fitted at shift 0 because the new windows should start at film onset.
Score of an EEG episode with an audio episode at shift k: circular correlation between decoded and true envelope, divided by the standard deviation over
all candidates and all shifts (z). Shift k > 0: the EEG is late with respect to the film.

- **Nominal window**: k between -0.5 and +0.5 s. In the old files Season 9 peaked between 1.4 and 1.9 s, that is about -0.4 to +0.1 s here.
- **Pooled score of a season**: sum of the own-episode curves over episodes / sqrt(n), maximum in the nominal window.
- **Rank**: position of the right audio among the 30 candidates (28 for training episodes, without S09E09-10, if these are not to be read), by maximum in the nominal window.
- **p value**: the same statistic with every episode given a wrong audio and a random circular shift of at least 20 s, 10,000 draws.

Decoders: (A) fitted on S09E01-08, leaving out the tested episode; (B) for Season 7, fitted on the other nine episodes of Season 7.
S09E09-10: one fixed check with decoder A, only alignment, nothing is chosen on them. They never enter a fit.

## Criteria

1. **The test is valid** if Season 9 (E01-08) has pooled z > 5, p < 0.001 and the right audio first in at least 6 of 8. Otherwise stop and say so.
2. **Season 7 matches** if, with decoder A, pooled z > 5, p < 0.001, and the right audio is first in at least 7 of 10; and decoder B gives p < 0.01.
3. **Season 7 does not match** if pooled z < 3 with both decoders in the nominal window, and the wide search below finds nothing.
4. Anything else is **undecided**, and the episodes are described one by one.

A single episode counts as matched if its p value in the nominal window is below 0.05 after Holm correction over the episodes of its season.

## Wide search (for Season 7 in any case, for Season 9 as a reference)

- Own audio, shifts of -15 to +15 s; all candidates at all shifts (swapped episodes).
- Linear drift: -3 to +3 s per episode in steps of 0.5 s, with offsets of -10 to +10 s. Also the two halves of each episode separately.
- Null for each: the same search on wrong audio, so the number of attempts is included. Holm over the episodes.

## Controls

- EEG of one episode against audio of the others (part of the rank and of the null).
- EEG shifted in time by 60 s: the peak must move by 60 s and the nominal window must fall to chance.
- The primary results are computed again with separate code (other filter, explicit time-domain regression, no shared functions).

## If Season 7 does not match

Only these, in this order, and any hit counts as a hint and not as a result: csv times; old against new audio; drift; blocks of 180 s with different
offsets; envelope of single audio channels (front, centre) in place of the mean. Then stop.

## Not done here

No video decoder is trained or evaluated. Fixed limits: 8 cores, 40 GB, CPU only, at most 8 GB of new files.

## Log of deviations and events
- 07:38-08:09. Download (40 files, all checksums correct), audio of 30 episodes (8100 files, all checksums correct), file checks, `align.py`. No deviation.
- Main result as planned: Season 9 valid (pooled z 8.7, p 0.0001, 6 of 8 first). Season 7 fails criterion 2: pooled z 2.4 (decoder A, p 0.098, 1 of 10 first)
  and 2.3 (decoder B, p 0.12, 0 of 10 first). The wide search has isolated hits with decoder B only, at different shifts (S07E02 -8.4 s, S07E08 +6.4 s,
  S07E09 +2.1 s), so criterion 3 is not fully met either. Taken to the letter, the outcome for Season 7 is "undecided".
- `verify.py` ended with an error while saving (integer type) after printing all results; fixed and run again, no change to the computation.
- Not in the protocol: `align.py` also printed Season 9 with a decoder fitted on Season 7 (z 5.0, p 0.0001). That p value is wrong: one decoder is shared by
  all episodes, so the right null needs decoders fitted on wrongly paired Season 7. It is computed in `explore.py`.

### Follow-up, written at 08:20 before running it (exploratory, `explore.py`)

Reason: Season 9 shows useful EEG both before and after the 0-500 ms window (bumps at -0.35 and +0.4 s in the shift scan), so a stronger decoder is possible,
and the raw EEG gave a stronger Season 9 before. More power makes a negative on Season 7 more informative.
1. Decoder window chosen on S09E01-08 only, among 0-0.5, -0.4 to 0.6, -0.4 to 1.0, 0.2 to 1.0 s, by leave-one-out pooled z at 25 Hz. Then fixed.
2. Applied to Season 7, own audio, for the new files and for the raw EEG (`raw50`, cut with the new csv times). Statistics: pooled z in the nominal window; pooled z within
   +-15 s; per-episode z within +-15 s; all with the wrong-audio null of the same search.
3. Rule: a common shift of Season 7 is a "hint" only if the pooled +-15 s search has p < 0.01 in both EEG versions at the same shift (within 0.3 s).
4. Blocks of 180 s: sum over the six blocks of the best z within +-5 s, against wrong audio. Season 9 as reference.
5. Front channels only and centre channel only, in place of the mean of the channels.
6. Null for the decoder fitted on Season 7 and tested on Season 9, with randomly shifted Season 7 pairs.
Then stop, as the protocol says.

### After `explore.py`, 08:45
- The rule of point 3 is not met: no common shift of Season 7 in the pooled +-15 s search (new files p 0.23-0.46, raw EEG p 0.15-0.45 with decoder A).
- The Season 7 to Season 9 transfer has p 0.04 with the right null, not 0.0001.
- The centre channel gives a much stronger test: Season 9 raw EEG pooled z 16.6 and 8 of 8 first, new files 13.8 and 8 of 8. Season 7 stays at 1.7 and 1.9 at the nominal time.
- **Seen by looking at the table, so not a result:** with raw EEG and centre channel, the best shift within +-15 s of 8 of the 10 Season 7 episodes lies between +0.9 and
  +2.3 s, with a different value for each episode: E01 1.16, E02 1.32, E03 2.24, E04 1.92, E05 0.92, E06 -0.92, E07 1.44, E08 1.76, E09 2.08, E10 -0.20.

### Deviation: one confirmation on another person, written before running it (`confirm.py`)
The protocol said to stop here. One more step is taken because the pattern can be tested on data that did not produce it: subject 2 saw the same Season 7 episodes, and
his raw EEG is already on the server. Only the small csv files of `sub-0002` are downloaded.
- Decoder: subject 2 raw EEG, centre channel, window -0.4 to 1.0 s, fitted on S09E01 and E03-08 (E02 left out: its log time was already known to be wrong).
- Valid if Season 9 of subject 2 has pooled z > 5.
- C1 (main): each Season 7 curve of subject 2 is read at the shift found in subject 1 for that episode, +-0.3 s in common, and pooled. Null: wrong audio and random shifts.
- C2: number of episodes of subject 2 with the best shift within +-15 s between +0.7 and +2.5 s. Null: the same count with wrong audio.
- C3: C1 against the 10 shifts reassigned to the wrong episodes (is the value specific for the episode?).
- Confirmed if C1 has p < 0.01. C2 and C3 describe what is shared. If C1 fails, the pattern is reported as an unconfirmed hint.
- Then, only as description: curves of the two subjects added, shift of each episode, in the whole episode and in its halves.
- Picture against sound, no EEG: ridge from picture motion (8 frames per second, 96 areas) to the centre-channel loudness, leave one episode out, fitted on Season 9. Valid if
  Season 9 peaks within 0.25 s of zero with pooled z > 5. If Season 7 peaks at the EEG shift of each episode, the sound clips are early with respect to the picture clips and the
  picture may match the EEG at the logged time; if it peaks at zero, sound and picture are both displaced with respect to the EEG.

### After `confirm.py`, 08:55
- Subject 2 is valid (Season 9 pooled z 11.3). **C1 confirmed**: z 6.2 at an offset of 0.00 s from the shifts of subject 1, p 0.00005. C3 p 0.0003. C2: 3 of 10, p 0.017.
- The picture-against-sound test is not valid: Season 9 has no peak at zero. It says nothing.

### Last step, written before running it (`theme.py`, no EEG)
Is the displacement of Season 7 inside the published clips, between sound and picture? The opening titles have the same song and the same pictures in every episode.
Find the song in the envelope and the title pictures in the frames, by matching with Season 9 episodes, and take the difference sound minus picture.
Reference: Season 9, where the difference must be the same in all episodes (within 0.15 s), otherwise not valid.
If the sound of Season 7 comes earlier than the picture by the shift seen in the EEG, then the sound clips are displaced and the picture agrees with the logged time.
If the difference is as in Season 9, sound and picture are both displaced with respect to the EEG.

### After `theme.py`, 09:05
- By its own rule the check is not valid as planned: in Season 9 sound minus picture is not constant (+0.1 to -1.3 s). But it is not noise: it follows the time of the song,
  about -0.0094 s for each second of film. Sound clips last exactly 4.000 s. Hypothesis: **picture clips advance by 95 film frames (3.9623 s), not 4 s**, so that the picture falls
  behind the sound and the EEG by about 0.038 s per clip, 10 s at the end of the episode. This was not looked for; it needs its own tests.

### Tests of the picture clock, written before running them (`picture_clock.py`, no EEG)
1. Are the video clips of the new version the same files as the ones used here? sha256 of all 8100.
2. Clip borders: if a clip has frames 0, 3, ..., 96 and the next one starts at frame 95, the first frame of the next clip is nearer to frame 93 than an ordinary step of 3;
   if it starts at 96 or 97 it is as far or farther. Reported for each season and each sixth of the episode.
3. Sound against picture motion (the model that failed in `confirm.py`), with the picture put on a clock of N frames per clip, N from 92 to 100 in steps of 0.25.
   Confirmed if Season 9 peaks at N = 95 +- 0.25 with z > 5 at a shift within 0.25 s, and the two halves of the episodes agree. N = 96 (4.004 s) is what the README implies.
   The model is fitted again for each N, leaving one episode out.
4. With N fixed, sound minus picture of each Season 7 episode, from the song and from test 3.
Not done: any test of EEG against pictures. If the hypothesis holds, whether to repeat the video experiments is for Luigi to decide.

### After `picture_clock.py`, 09:15
- Test 1: all 8100 video files are identical to the ones used before.
- Test 3 **confirms the hypothesis**: N = 95 gives z 19.8 at 0.00 s, 10 of 10 episodes, both halves; N = 96 and every other value give nothing. Also right for Seasons 7 and 11.
- Test 2: the written prediction was wrong in the detail (the last of the 33 frames is film frame 94, not 96), and the numbers fit 95 frames per clip: border steps of 1, 2 and 4
  film frames give differences of 1.24, 1.94 and 3.07 against 2.32 for 3 frames.
- Test 4: with this clock sound and picture agree in all 30 episodes within 0.125 s. So the shift of Season 7 concerns sound and picture together, not one against the other.
- Second computation of the two late findings with separate code: `verify2.py`. It also reads the new files at the Season 7 shifts (same recording as the raw EEG of
  subject 1, so not an independent confirmation).
- `verify2.py`, 09:25. Titles: slope 1.00947 against 1.00952 expected for 95 frames, residual 0.018 s: confirmed. Season 7 shifts in subject 2 with the second code: only p 0.028.
  That code used the short decoder window (0-0.5 s) and a filter from 0.5 Hz, while `confirm.py` used -0.4 to 1.0 s. It is run once more (`verify3.py`) with the window of
  `confirm.py`, everything else unchanged, and with Season 9 as a reference. Both results are reported.
- `verify3.py`, 09:35. With the window of `confirm.py`: subject 2 at the shifts of subject 1 z 3.3, p 0.001 (Season 9 mean r 0.039, Season 7 0.022); subject 1 raw z 6.2 (shifts chosen on it);
  subject 1 new files z 4.0, p 0.0001 (Season 9 r 0.049, Season 7 0.022). At the logged time Season 7 is at chance in all three (p 0.08-0.13).

## Outcome

1. **Season 9: matches the sound** at the logged time in the new files (valid by criterion 1).
2. **Season 7: does not match at the logged time.** By the letter of the criteria "undecided", because of isolated hits in the wide search. Afterwards, with a stronger decoder:
   right episodes, but the EEG is late by 0.9 to 2.2 s, a different value for each episode, confirmed on subject 2 (z 6.2; second code z 3.3). Singly significant after
   Holm with the two subjects together: E01, E02, E04, E07, E08. Not singly: E03, E05, E09, E10 (near zero). E06: not found. The cause of the shifts is unknown.
3. **Picture clips advance by 95 film frames (3.9623 s), sound clips and EEG by 4 s**, in all three seasons. Pairing clip i with EEG windows 5i to 5i+4, as the README says and as we
   did, puts the picture up to 10 s behind the EEG. Measured on sound and picture; the consequence for the EEG is deduced from the EEG-sound match.
4. Deduced, not tested: our earlier CineBrain experiments with pictures (encoder, scene cuts) used the 4 s clock and so had wrong pairs for most of each episode.

Corrected start of picture clip i in the new EEG files: 1000 * (i * 95 * 1001 / 24000 + shift of the episode) samples, shift 0 in Season 9.
No video decoder was trained or evaluated.
