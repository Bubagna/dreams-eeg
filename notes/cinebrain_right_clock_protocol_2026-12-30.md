# CineBrain with the right picture clock: can the clip be told from the EEG? Training episodes only

Written on 30 December 2026, before computing any score between EEG and pictures with the right clock. The log at the end lists what was done in which order and every deviation.

## Question

Our earlier CineBrain experiments paired picture clip i with the EEG from 4 i seconds. The clip really starts at i x 95 x 1001/24000 s (3.9623 s per clip, see
`cinebrain_new_files_protocol_2026-12-30.md`). With the right pairs, can the clip a person was watching be told from the EEG better than chance?

## Data

- **Season 9, episodes 1 to 8 only**, 269 clips per episode (the last one is left out, as before). S09E09-10 are never loaded: the code refuses them.
- Subject 1: corrected files of 23 December (`new1`). Subject 2: raw EEG, cleaned by `raw_clean200.py` (scanner and heartbeat artefacts). Subject 6: the same cleaning. Subject 1 with
  the raw EEG is a secondary check.
- Start of the film in the raw recordings: the time in the log. The authors' new csv files give times 0.08 to 0.10 s later than the old ones for the same recordings, so subjects 1 and 2 use the new
  times; subject 6, whose new csv we do not have, uses the old time + 0.09 s. Subject 2, S09E02: the log is wrong, 1.80 + 0.09 = 1.89 s is used.
- Then `clean_episode` as for the encoder: 0.5-40 Hz, median over scanner volumes removed, median reference, clipping at 5, whitening 0.1; 100 Hz. Nothing is tuned here.
- Pictures: SigLIP 2 embeddings of 8 frames per clip (film frames 6, 18, ..., 90 of the 95).
- What was already known: these episodes were used many times with the wrong clock. The settings of the encoder were chosen on them (subject 1, wrong clock), and its repaired output layer on EEG Moments.

## Models, both leave one episode out, each person alone

1. **Ridge regression** (`ridge.py`): the EEG from 0 to 1 s after each frame (64 channels x 26 lags, below 11 Hz) predicts the embedding of the frame. The time course is kept, and the window covers the delay of the
   brain. Chosen inside the seven training episodes by a second leave-one-out: penalty (5 values), dimensions of the picture space (8, 32, 128), and average of the 8 frames or frames in order.
2. **Repaired encoder** (`encoder.py`, the `fine` output of `eeg_moments/net.py`), window from the start of the clip to 0.5 s after its end. Chosen inside the training episodes (three inner folds, one seed):
   (dimensions, steps) among (32, 250), (32, 750), (32, 1500), (128, 750). Then five seeds on the seven episodes, predictions averaged. Everything else as in `frozen.json`.

Targets: centred per episode, position in the episode removed (smooth template of the training episodes), scaled by the inverse square root of the standard deviation along the principal directions.

## Main measure

Mean rank of the right clip among the 269 clips of its episode (0.5 = chance), averaged over the three persons.
**p value:** the pairing is shifted circularly by 5 to 264 clips within each episode, with the same shift for the three persons because they saw the same film, 20,000 draws, one-sided.
Shifts keep the similarity of neighbouring clips and of neighbouring EEG. The two models are corrected together with Holm. Interval: blocks of 20 clips drawn again, same blocks for the persons. As a second
view of the uncertainty, a t interval with the eight episodes as units.

**Protection from the position in the episode**
- The position is removed from the targets, and the shift test compares with the same EEG paired with other moments.
- **Near rank**: the same, but only among the clips within 30 clips (2 minutes) of the right one. Same test.
- EEG-free baseline (computed before writing this, `baseline.py`): the average of the training episodes at the same position gives 0.555 (0.578 if smoothed) when the position is left in the targets, and near rank 0.52.
  With the position removed from the targets, as here, it gives less than 0.5 (0.19 to 0.45), so knowing the position cannot create a success under this score.

## Verdict, fixed now

The **positive control** (loudness of the sound, sound clock of 4 s, same ridge code and score) must have pooled p < 0.01; otherwise nothing can be concluded.

- **Seen**: for at least one of the two models, (a) pooled p < 0.05 after Holm, (b) near rank p < 0.05, (c) pooled rank higher with the right clock than with the old one.
  If this holds, but with the sound removed from the EEG the pooled p is above 0.05, the verdict is "seen, but it may be only the sound".
- **Not seen**: both models have pooled p > 0.05 before correction, and the smallest rank that the ridge test sees in 80 % of the cases is at most 0.52.
- **Undecided**: anything else.

Single persons: p values corrected with Holm over the three persons, as description. In every case the test episodes stay closed, and what to do next is decided separately.

## Comparisons and controls

- The same code with the old 4 s clock.
- **Scan** with the ridge, everything chosen again at each point: lag of the picture from -10 to +10 s in steps of 0.5 s, and film frames per clip from 92 to 98 in steps of 0.25. Beyond the end of the episode the EEG wraps
  around (last clips only). A true effect should peak at 95 frames and at a lag near zero. Description, no p value for the best point.
- **Sound**: loudness and its rises (-0.5 to 1 s) regressed out of the EEG, then the ridge again.
- **Group decoder**: standardised similarities of the three persons added. Secondary.
- **Sensitivity**: null mean + (1.645 + 0.842) x null sd. And artificial signals: EEG moved by a random time (at least 60 s) plus a linear response to the first 8 picture dimensions, random over the electrodes, at
  0.03, 0.1, 0.3 and 1 % of the variance of the EEG, through the whole ridge code: share of the runs with pooled p < 0.05, and the mean rank.

## Second measure: scene cuts

The strongest visual signal, to see if the pictures now agree with the EEG at all. Subjects 1, 2 and 6 together, raw EEG, S09E01-08. Cuts of `find_cuts.py` (the same 2618) put on the right clock: middle of the interval between
the last old and the first new frame. New start times as above. The analyses are the old ones, unchanged (`cut_response.py`, `cut_response4.py`):
- C1: response that repeats across episodes, six occipital electrodes, 50-350 ms.
- C2: decoder of the cuts on the posterior half, sound removed, lag 0.
Two tests, Holm. **Cuts seen** if one of them has corrected p < 0.05 and its statistic is larger than with the old times. The old times are run with the same code (they must give the old numbers).
C2 is also scanned over frames per clip. As a supporting measure, the same decoder for the amount of change of the picture (mean absolute difference between frames), which is continuous.
The cuts do not change the verdict on the clips. Eye movements after a cut would count as an effect here, so "seen" does not mean visual cortex.

## Secondary: more data

Subjects 1 and 2: training on the seven episodes plus S07E01, E02, E04, E07 and E08 (EEG late by 1.12, 1.12, 1.92, 1.48 and 1.60 s), test on the same Season 9 episodes. Difference from seven episodes. Not part of the verdict.

## Second computation

After the main result, the ridge number at the right clock is computed again with separate code that shares no function with the first: own reading and filters, kernel form of the regression, own ranks and shifts.
Agreement: pooled rank within 0.01 and the same side of p = 0.05.

## Limits

No test episodes, no downloads, no change to earlier code or data. New files under 5 GB.

## Log
- Before this text: `prepare.py` (EEG of the allowed episodes cleaned and cut, no scores) and `baseline.py` (no EEG). The loudness control was started while this was being written; it reads no pictures.
- 17:33. Protocol frozen, before any score between EEG and pictures with the right clock. Already run: `cuts.py old`, which repeats the old numbers of the cuts (C1 p 0.355 and 0.762 for subjects 1 and 2,
  C2 r 0.0134 for subject 6). With the three persons together and the old times: C1 p 0.67, C2 r 0.0127, p 0.0009.
- Main ridge result (`ridge.py main`): right clock 0.4967, p 0.82, near rank 0.5006, p 0.42; old clock 0.4930, p 0.97. The control on the sound passes: 0.5230, p below 0.001.
- Cuts with the right times (`cuts.py new`): both tests are now clearly positive (C1 p 0.0001, C2 r 0.0345, p 0.0009; with the old times p 0.67 and r 0.0127). But C2 is best when the EEG is read 0.3 s earlier than planned.
- **Added after seeing the cuts, exploratory:** `timing.py`, which measures the delay between the film clock and the response to the cuts. Reason: if the pictures reach the eyes earlier than the clock says,
  the planned window of the ridge (0 to 1 s) loses the first response, and the negative main result would be partly due to the window. The planned main result and its verdict do not change.
- The machine is now shared with two other agents: at most 8 cores and 3 jobs. `timing.py` was cancelled after one minute for this reason and queued again. The scans and the artificial signals were cancelled
  before starting and will be submitted later.
- **Error found in the old decoder of the cuts** (`target()` in `cut_response3.py`, used by `cut_response4.py` and `cut_replication.py`): cuts that fall after the end of the recording were not dropped but moved to its
  last sample, where they make one large false event. It showed up in the scan of `cuts.py`, where the values from about 96 frames per clip upwards were absurd (r up to 0.19), so that scan is not valid there.
  `cuts_edge.py` counts these cuts and drops them. Right clock: none, so the new C2 result is not touched. Old times: 11 cuts, and without them C2 falls from r 0.0127 (p 0.0009) to 0.0055 (p 0.022);
  subject 6 alone, the "confirmation" of 22 December, falls from p 0.0019 to p 0.057. That old confirmation was therefore mostly this error.
- `timing.py` was stopped by the memory limit after subject 1; run again with single precision, nothing else changed.
- Scan of the cuts with late cuts dropped: a single narrow peak at 95.00 frames per clip (z 12.4; every other value on the 0.25 grid below 2). The clock is now confirmed on the EEG itself.
- `timing.py`, subject 1: the cuts are readable from a single moment of the EEG between -0.08 and +0.18 s, best at +0.02 s. No brain answers in 20 ms, so the pictures probably reached the eyes about 0.1 s or more
  before the time given by the clock. The planned window of the ridge (from 0 s) then starts too late.
- **Follow-up of the main measure, written before running it (`follow.py`), exploratory:**
  1. `wide`: the ridge again with the EEG from -0.52 to +1 s around each frame, everything else unchanged (nested choices, near rank, shift test, old clock, group decoder).
     Rule: the clips count as "a hint" only if pooled p < 0.025 (this is a second try) and near rank p < 0.05. A hint is not "seen": the verdict of the protocol stays that of the planned test.
  2. `sound`: `wide` with the sound regressed out. 3. `position`: planned window, position in the episode left in the targets, to be sure that removing it did not hide an effect.
  4. `more`: `wide` with the five Season 7 episodes in training. The scans over lag and clock are run with this window (coarser grid of lags, because each point takes longer).
  The encoder is not repeated: its window already covers the whole clip, and losing the first 0.1 s of 4.5 s matters little.
- `ridge.py sound` and `more` (planned window) are still run as planned.
- `timing.py`, the other persons (after `follow.py` had been written and queued): subject 6 is readable from -0.30 s, with peaks at -0.26 (z 5.1) and -0.04 s (z 9.0); subject 2 and the raw EEG of subject 1 have only weak
  peaks (z below 3), in subject 2 also at -0.34 and -0.22 s. So the pictures reach the eyes roughly 0.1 to 0.3 s before the clock says. The size of this fixed offset is not measured well and its cause is unknown.
  It does not change within an episode in subject 6. The window of `wide` (from -0.52 s) covers it.
- `follow.py wide`, right clock: 0.5019, p 0.31; near rank 0.5081, p 0.017; subject 6 alone 0.5146, p 0.016 (not corrected). By the rule written above this is **not** a hint, because the pooled p is above 0.025.
- **One more follow-up, written before running it, exploratory (`follow.py change`).** The cuts are clearly in the EEG, the content of the clips is not. Question: can the clip be told from *when* the picture changes? Same ridge and
  same rank, EEG from -0.52 to 1 s, but the target is the amount of change of the picture (mean absolute difference between frames, 32 values per clip, in place of the embedding), with and without the sound
  regressed out of the EEG, right and old clock. Rule: "seen" for this measure if with the sound removed pooled p < 0.01, near rank p < 0.05, and the old clock is lower. It says that the EEG follows
  the rhythm of the film. It would not change the verdict on the content of the clips.
- Encoder, right clock (planned): 0.5129, p 0.0056, near rank 0.5130, p 0.0013. After Holm p 0.011, so conditions (a) and (b) of "seen" hold for the encoder. Condition (c), the old clock, is still running.
- The protocol asks for the control "sound removed" but it was only planned for the ridge. It is needed for the model that passes, so it is added now for the encoder, before knowing the result with the old clock.
  Same settings and nested choices, sound regressed out of the EEG as for the ridge. The rule is the one already written: pooled p above 0.05 means "seen, but it may be only the sound".
- Encoder, old clock (planned): 0.5091, p 0.092, near rank 0.5050, p 0.15. So condition (c) holds in the letter: 0.5129 is higher than 0.5091. **But the difference is not significant** (computed after seeing the numbers,
  exploratory): +0.0038 [-0.008, 0.015], p 0.29; among near clips +0.008 [-0.003, 0.018], p 0.042. In the first third of the episode, where the two clocks differ by at most 3.4 s, both give 0.526; in the last third
  0.506 and 0.497. With the right clock the rank is highest at zero shift and is back to 0.5 within about 5 clips, with the old clock it is flat over many clips.
- Ridge, sound removed (planned): 0.4965, p 0.82. `follow.py`: `wide` old clock 0.4936; `wide` with sound removed 0.5012, p 0.38; `position` 0.4966, p 0.80, so removing the position did not hide an effect.
  Five more episodes of Season 7 (planned): 0.4995, p 0.54, against 0.4930 with seven episodes, persons 1 and 2; with the wide window 0.4962 against 0.4956. More data do not help the ridge.
- Encoder with the sound removed (control added before the result of the old clock was known): 0.5151 [0.505, 0.525], p 0.0012, near rank 0.5147, p 0.0005. The result is not only the sound.
- Second computation. Ridge (`second.py`, planned): 0.4943, p 0.95, against 0.4967, p 0.82: it agrees by the rule above. For subject 1 alone the two codes differ more, 0.480 against 0.499; the second is below chance in
  all eight episodes and I have no explanation for it. Encoder (`second_encoder.py`, added because the encoder is the model that passes; written before knowing the old clock and the control on the sound):
  0.5157, p 0.0009, against 0.5129, p 0.0056: it agrees by the same rule. Single persons change between the two codes (subject 1 0.5235 and 0.5142, subject 2 0.5041 and 0.5179, subject 6 0.5111 and 0.5150).
- `follow.py change` (exploratory, rule written before): with the sound removed 0.5299 [0.523, 0.537], p 0.00005, near rank 0.5296; old clock 0.5046, p 0.12. By its rule: seen. The EEG follows the rhythm of the changes.
- `follow.py scan sub06` (wide window): highest at a lag of -0.5 s (0.5211), next to zero, and nothing far from it. Over frames per clip there is no clean peak: 0.5146 at 95.00, but also 0.5160 at 96.00.
  So for the content of the clips the scan of the clock does not single out 95; the scan of the cuts does.
- 22:50. The session was interrupted for about one hour and then resumed. Still missing from the plan: the artificial signals (six runs in place of a number that had not been fixed) and the scans of subjects 1 and 2. They
  started at 23:47, after the connection to the server had failed for a while. The scans of the planned window (0 to 1 s) are not run: they were replaced by those with the wide window, as written above.

## Outcome, by the rule fixed before

**Seen**, for the encoder: (a) pooled p 0.0056, 0.011 after Holm; (b) near rank p 0.0013; (c) 0.5129 with the right clock, 0.5091 with the old one. Positive control passed (0.5230, p 0.00005). With the sound removed p 0.0012.
**The ridge does not see it** (0.4967, p 0.82). What the rule does not say, and must be read together with it:
- The effect is tiny: 0.513, where knowing only the position in the episode gives 0.555 to 0.578 under a score that leaves the position in.
- (c) asked only for a higher number. The difference between the clocks is not significant (p 0.29), so this measure alone does not show that the clock is what made it work.
- With the eight episodes as units the interval is 0.499 to 0.526. Only subject 1 passes alone after correction (p 0.032), and in the second code it is subject 2 (p 0.043).
- Cuts seen: C1 and C2 both pass with the right times. A response may come from the eyes and not from the visual cortex; this was not tested.
The test episodes S9E09-10 stay closed. What to do next is decided separately.

## 31 December, 11:36 (written just before the jobs started). The shift test is too generous: the outcome above is suspended

Found in the planned runs with artificial signals. With the EEG of each episode moved by a random time and **no** signal added, the ridge gives p 0.025, 0.086, 0.47, 0.015, 0.021, 0.78: three of six below 0.05, where 0.3 are expected.
Likely cause: the test moves only the episode that is tested and keeps the trained models. A chance resemblance between episodes A and B helps twice, when A is tested and when B is tested, but in the moved versions the two are
independent. Then the real spread is about 1.41 times the one of the test (the six runs give about 1.5). This touches every p of this protocol from leave-one-episode-out. It matters where p is not tiny: the encoder.
This check decides the verdict, so it is not one more exploratory test. **Written before running it**, knowing the numbers above and that a factor of 1.41 would bring the encoder to about p 0.04, 0.08 after Holm:

- `null.py`: the EEG of each episode is moved by a random time (at least 60 s, wrapping), the same for the three persons, **before** training, and everything is trained again. 60 runs for the ridge with its nested choices.
  40 runs for the encoder with the settings chosen in the main run for each person and episode (choosing again would take three times longer), 5 seeds as in the main run. The numbers of runs are fixed; no stop before.
- One extra encoder run without moving, to check that this code gives back the main result.
- Corrected p: one-sided, t distribution with the mean and standard deviation of those runs (factor sqrt(1 + 1/n)), for the rank and the near rank. The plain count of runs above the observed value is given too.
- **The verdict uses the corrected p in the same rule**: "seen" if (a) p < 0.05 after Holm, (b) near rank p < 0.05, (c) as before; "not seen" if both models have uncorrected p > 0.05 and the ridge sensitivity with the
  corrected spread is at most 0.52; "undecided" otherwise. For the sound removed, and for the second encoder, the same spread is used. The verdict by the uncorrected test ("seen") is reported next to it.

### Results of the correction (1 January 2027)

- All runs finished (60 and 40). The run without moving gives back the main result exactly (0.5129), so the code is the same test.
- Ridge: mean 0.5005, spread 0.0053, against 0.0036 in the shift test: ratio 1.47. The shift test gives p < 0.05 in 11 runs of 60 (3 expected). Encoder: mean 0.4998, spread 0.0074 against 0.0063: ratio 1.17; 2 runs of 40.
- Corrected, right clock. Ridge 0.4967 [0.486, 0.507], p 0.76. Encoder 0.5129 [0.498, 0.528], p 0.043, **0.087 after Holm**; near rank p 0.009. By count, 1 run of 40 is as high as the encoder (p 0.049), none for the near rank (p 0.024).
  Persons, encoder: p 0.060, 0.34, 0.14. Encoder with the old clock p 0.11; sound removed p 0.023; second code p 0.020 (0.039 if doubled for two models, so the two codes fall on the two sides of the limit after Holm).
- Corrected, positive control (ridge, loudness): p 0.00005, still passed; persons p 0.0001, 0.092, 0.029. Exploratory: `wide` near rank p 0.074 (was 0.017); `change` with the sound removed p < 0.00001.
- Corrected sensitivity, 80 %: ridge 0.514, encoder 0.518 (0.520 with Holm). Artificial signals: a response with 0.03 % of the variance of the EEG gives 0.523 to 0.534 in the ridge in six runs of six, 0.1 % gives 0.579.
- The cuts were not corrected. C1 and C2 have z 18 and 12, so a factor of 1.5 does not change them. They were not computed again with separate code, and neither was this correction.
- Scans of subjects 1 and 2 with the wide window: no peak at zero lag or at 95 frames. Only subject 6 has one near zero.

## Final outcome

**Undecided.** The encoder does not pass (a) with the corrected p, and its uncorrected-for-two-models p is below 0.05, so "not seen" does not hold either. By the shift test as first written the word would have been "seen"; that test was shown to be too generous, so it is not
used. **The cuts are seen**, and only with the right times. The test episodes S9E09-10 stay closed.
