# EEG Moments: is the slow late signal real? Replication in subjects 3-6. Protocol (27 Dec 2026)

Written before any file of subjects 3-6 was opened (the download was started just before, job 1011) and before any decoding result on them. Changes are added at the end with date and reason.

## What was already seen (subjects 1 and 2 only)
Ridge from EEG to the SigLIP 2 text embedding of the video descriptions, 1000 training videos, five folds, 200 candidates, mean percentile rank, chance 0.5.
- The two measures fixed in advance for 1.0-2.9 s (eyes removed, a parabola removed from every trial) were at chance: rank 0.508 and 0.482, categories 0.506 and 0.500.
- The same window *without* removing the parabola gave 0.559 and 0.579. This was found **after** looking at the results. Mostly occipital (0.549, 0.578; frontal 0.509, 0.514), nearly a constant level
  (mean of the window alone 0.560, 0.582), person 0.61/0.66, animal 0.60/0.68. After removing what 0-1.0 s predicts linearly: 0.519, 0.525. Eyes alone in the same window: 0.547, 0.544.
- Because it was selected after the fact, its size is probably overestimated. It may be false, the tail of the first response, or an artefact of filter, baseline, drift or eyes.

## Data
Subjects 3, 4, 5, 6 of OpenNeuro ds008257 (CC0): published epoched EEG and eye tracking, same kinds of file as for subjects 1 and 2. Only the 1000 training videos. The trials of the 102 test videos are dropped when the
files are converted (`prepare_train.py`), so no array used here contains them; the published noise ceiling, which comes from the test videos, is not read. They stay available for a later study.
A subject is left out only if the files are corrupt or do not match their description. A video with no trial that has eye data in a subject is left out for that subject. Both would be logged before decoding.

## Primary measure (one per subject)
Exactly the row "eyes removed" of `semantic/followup.py`: target `semantic`, EEG 1.0-2.9 s in 50 ms bins, eyes removed (linear), no parabola, five partitions (seeds 100-104), all settings unchanged and imported from `sem.py`.
- p: 1000 permutations of the pairing inside fold and quarter, whole model refitted (alpha included), on partition 0; the observed value is the mean of the five partitions (conservative). One-sided. Holm over the four subjects.
- 95 % interval: bootstrap over videos (10,000).
- Smallest visible effect: 0.5 + 2.241 x SD of the permutation null + 0.842 x bootstrap standard error (80 % power at the strictest Holm step).
- **A subject succeeds** if the corrected p is < 0.05, the lower end of the interval is above 0.5, and none of its controls fails.

**Group**: mean over the four subjects of the rank of every video. Interval: bootstrap over videos, the same videos drawn in all subjects. p: the permutations are the same in all subjects (same seeds and folds), so the mean
of the four nulls is the null of the mean. The group succeeds if p < 0.05 and the lower end is above 0.5. This is about these four people and this set of videos. For people in general there are only four values: the
mean with a t interval (3 degrees of freedom) is reported as a description.

| Verdict | Rule |
|---|---|
| **Replicated** | group succeeds and at least 3 of 4 subjects succeed |
| **Partly replicated** | group succeeds and 0, 1 or 2 subjects succeed |
| **Not replicated** | the group does not succeed (single subjects that succeed are named) |
| **Not claimed** | a control fails at group level, whatever the rank is |

"Replicated" only means that the EEG of 1.0-2.9 s, with its slow part, goes together with the description of the video in new people. It does not say where that comes from. That is the job of the secondary measures.

## Secondary measures (fixed now; group p with Holm over these six; per subject p uncorrected)
1. **Beyond the tail**: the primary after removing what the EEG of 0-1.0 s (eyes removed) predicts linearly, cross-fitted (`remove` in `sem.py`).
2. AUC of **person**. 3. AUC of **animal** (columns of the same seven-label ridge as before).
4. **Occipital** channels alone (18).
5. The **original parabola version** (B1 of the previous protocol).
6. **Nonlinear eye removal** (squares and products too).

Removal in 1 cannot be complete, because the averages over at most six repetitions are noisy. So a small positive value is expected even if the late signal is *only* a tail. Reference by **simulation of a pure tail**, per subject: the video
means of 0-1.0 s are shrunk by their reliability between the two sessions, a ridge maps them to the late signal, real single-trial residuals (whole epoch, so that early and late noise stay correlated) are added, and the
size of the simulated tail is scaled until the simulated late rank equals the observed one. The same removal is then applied.
| 1 | Conclusion |
|---|---|
| does not succeed | nothing seen beyond the tail; effects under the smallest visible effect remain possible |
| succeeds, but not above the simulated tail (paired interval of the difference includes 0) | compatible with a pure tail |
| succeeds and above the simulated tail | something in the late signal that the first second does not predict linearly |
If 6 does not succeed at group level, the primary result is not called brain activity.

Descriptive only: frontal and temporal channels; mean of the window alone; window without its mean; 1.0-1.95 and 1.95-2.9 s; the first second as a reference; the other categories; R2 of the late signal predicted by the first second.

## Controls
Without the parabola, slow drift and the baseline (-0.1-0 s, subtracted from every sample) are inside the measure. They can create an effect only if they go together with the content of the videos.
Controls a-d are tested like the primary (1000 permutations). A control **fails** in a subject if p < 0.0125 and the lower end is above 0.5; at group level if p < 0.05 and the lower end is above 0.5.
- a. **Before the onset**, -0.1-0 s, eyes removed. A weak control: the baseline subtraction makes the mean of this window zero, so it cannot show information in the baseline *level*.
- b. **Preceding trial**: each trial of video v gets the EEG and the eye signals, 1.0-2.9 s, of the nearest earlier kept training trial of the same run (at most 3 trials back). Drift, sessions, runs, baseline and any
  link between order and content are the same, but video v had not been shown yet. The zero-phase filter could still leak backwards, so this covers it too. This is the main control for drift.
- c. **Position alone**: session and run (one-hot), trial number and its square, number of kept trials, averaged per video, in the same ridge.
- d. **Simulated leak**: what the zero-phase 0.1 Hz high-pass, the 40 Hz low-pass (smearing into the baseline) and the baseline subtraction would carry from the first second of another video into 1.0-2.9 s, added to the
  real trials; that other video is decoded. Real size (tested), and five times larger (description).
- e. **Broken pairs**: the whole analysis on shuffled targets, run before the true pairs, must be at chance; the mean of the permutation null of the primary must lie between 0.49 and 0.51.
- f. **Train/test leak check**: replacing EEG, eye signals and targets of the held-out videos with noise must leave the training data bit-identical.
- g. **Same quarter**: rank of the primary among the 49 other candidates of the same quarter (same sessions). If the group value is not above 0.5 (interval), the effect is a session effect and the control fails.
- h. **Eyes alone** in the same window. Not a pass/fail control: it is known to carry information. Reported next to the primary with the paired difference. Also reported: how well the EEG predicts mean gaze and pupil of held-out
  videos before and after the removal.

## Order
1. Convert the files, check counts, channels, sampling, missing values, quarters against sessions, eye coverage. 2. Reproduce with the new code the numbers of subjects 1 and 2 (rows in `followup.json`, tolerance 1e-3).
3. Leak check and broken pairs on subjects 3-6. 4. True pairs, once per subject, same code (`run_rep.py` refuses a second run). 5. Summary, separate recomputation from the saved score matrices, figure.
Subjects 1 and 2 also get the controls that did not exist before (b, c, d, g, tail simulation); these are exploratory for them.

Code `~/dev/dreams/eeg_moments/slow_replication/`, results `runs/eeg_moments_slow_replication/`.

## Log
- 27 Dec 2026, 19:50: protocol written (sha256 of the version without this log starts with dbe46117), download running. No file of subjects 3-6 opened.
- 27 Dec, 19:58: `run_rep.py` on shuffled targets of subject 1 (job 1013) runs to the end, everything at chance; the permutations are identical to those of `sem.py` (job 1012).
- Details fixed while writing the code, before any true pair of subjects 3-6: the simulated tail uses 100 principal components of the first second (found on odd videos, reliability measured on even videos), the relation between early and late
  is fitted across sessions, the size of the tail is searched on two partitions and the result is the mean of three simulations. Real residual epochs are dealt at random to the videos of the same session.
  "Above the simulated tail" is judged on the group: paired interval of the difference, videos resampled.

## Amendment 1, 27 Dec 2026, 20:05, before any file of subjects 3-6 was opened and before any result on them
Reason: the dataset README (read only now, after a note from the coordinating session) lists problems in the eye tracking. Subject 3: "more substantial eye movements", attributed by the authors to calibration difficulties with glasses.
Subject 4: eye data truncated in session 5 run 5 (39 of 66 trials), session 6 run 10 (23) and run 12 (33). Subject 5: eye data truncated in session 6 run 11 (50 of 66), EEG of session 7 run 16 has 64 of 66 trials.
- **Matching.** EEG and eye trials are joined on session, run and trial number, never on position, and the code stops if the two files give a different video for the same trial (`Subject` in `sem.py`; checked again in `prepare_train.py`).
  Trials without eye data are left out of every analysis that removes the eyes, as in subjects 1 and 2; the truncated runs therefore only lose trials.
- **Subject 3** stays in the primary analysis, in Holm and in the group. A poor gaze signal makes the removal incomplete, so it can only make a false positive *more* likely. Hence a stricter rule: the group result is also computed without
  subject 3 (subjects 4, 5, 6; same test), and the verdict **"replicated" additionally requires that this group succeeds too**. If it does not, the verdict is at most "partly replicated". Nothing else in the rule changes.
- **Ocular control without the eye tracker**, all subjects: in addition to the eye removal of the primary, the eight channels next to the eyes (Fp1, Fp2, AFp1, AFp2, AF7, AF8, F9, F10) are regressed out of the others at the same instant (per
  session, training trials only) and dropped. Tested like the primary, uncorrected p, outside the family of six. It is conservative, because these channels also pick up brain activity. If the group does not succeed here, an origin in the eyes is
  not excluded and this is said next to the verdict; for subject 3 the same is said if subject 3 alone does not (p < 0.05, lower end above 0.5).
- **Quality of the gaze signal**, reported per subject: rank correlation over trials of mean gaze x with F10 - F9 and of gaze y with Fp1 + Fp2, spread of the gaze, missing samples, trials without eye data.
- The runs on subjects 1 and 2 that had just started (jobs 1014, 1015) were cancelled without looking at them and are repeated, so that all six subjects use the same code.

## Log, continued
- 27 Dec, 20:23: download finished, 72 files, 29.5 GB, all MD5 sums match. 20:27: files converted (job 1019). Subjects 3/4/5/6: 5705/5631/5661/5331 kept EEG trials of training videos, of which 5002/5251/5587/4899 with eye data;
  every video has at least one trial with both in every subject, so no video is left out. 127 channels, names, order, times and preprocessing arguments equal to subject 1; no missing values, no flat channel, no duplicate, one quarter per session
  as expected; the video of every joined EEG/eye trial agrees. Subject 3 loses the most eye samples (7-9 % missing inside the kept trials). The four truncated runs only lose trials.
- **Amendment 2, 20:30, no decoding result on subjects 3-6 seen.** Subject 6 has a broken channel in session 1 (SD 1.3 mV, about 70 times the median, peak 53 mV) and a noisy one in session 6 (SD 0.18 mV). The primary is not changed (z-score and clipping at 5 SD
  limit their weight). Added as a sensitivity check, wherever a channel exceeds 5 times the median SD of its session: the primary with that channel replaced by the mean of the four channels that correlate best with it in the other sessions.
- 20:43: subject 1 finished (job 1017). All rows of `followup.py` reproduced to four decimals, the permutation null is identical.
- **Amendment 3, 20:46, seen: true pairs of subject 1 only.** The simulated pure tail as first written was not realistic: its first second was decoded at 0.573 instead of 0.697 (the largest components of the unwhitened signal are drift, so the content was
  lost), and the simulated late rank missed its goal (0.594 instead of 0.559). A tail that is hard to remove would hide a real effect. Corrected in `tail_rep.py`: channels whitened as in the pipeline, 200 components, first the size of the
  early signal set so that the simulated first second is decoded as well as the real one, then the size of the late one, four noise draws in the search and ten in the result. Its use in the protocol does not change. Tested on subjects 1 and 2
  before it is run on subjects 3-6. The simulation is not part of the primary rule. Nothing else in `run_rep.py` changed; the old simulation (rows `tail 0-2` in the files of subjects 1 and 2) is ignored.
- 21:04: simulated tail on subject 1 (job 1024): late rank matched (0.554 for 0.559), but the first second reached only 0.60 of 0.70, because the search stopped at a gain of 2. After the removal the simulated tail gives 0.515, the real data 0.519.
- **Amendment 4, 21:25, still no result on subjects 3-6 seen.** The search grid of `tail_rep.py` is extended to 7 for both sizes, so that the goal fixed in amendment 3 is reached. A first second that is too weak makes the removal look worse
  than it is (more is left), one that is too strong makes it look better; the first run is kept (`tail_grid2.json`) to show how much this matters.
- 20:54-21:13: leak check and broken pairs run for subjects 6 and 3 (job 1022, passed) and 4 and 5 (job 1025). True pairs of 3 and 6 started at 21:14 (jobs 1026, 1027); the job prints no rank.
- 21:30: broken pairs of 4 and 5 read: all at chance, null means 0.499-0.501, leak check passed (job 1025). Subject 2 (job 1020) reproduces `followup.py` to four decimals too. This last check was read after the true pairs of 3 and 6
  had started, but before any of their results was looked at.
- 22:26: simulated tail on subject 1 with the longer grid (job 1030): first second 0.663 of 0.697 at the largest gain (7), late 0.553 of 0.559, after the removal 0.499 (0.515 with the gain limited to 2).
- **Amendment 5, 22:30, no result on subjects 3-6 seen (jobs 1026-1028 finished, files not read).** The reference depends on the size given to the early signal, and neither version is exact: with gain 2 the first second is too weak (removal looks
  worse than it is), with gain 7 its variance is larger than in the real data (removal looks better). Both are therefore run on every subject, and "above the simulated tail" now requires the paired interval of the difference to be above 0
  for **both**. If it holds for only one, the answer is "not decided by this simulation".
- 28 Dec 2026, 01:20: all jobs finished (true pairs 1026, 1027, 1028, 1029; simulated tails 1030-1037), first look at the results of subjects 3-6 with `summarise_rep.py`; `verify_rep.py` agrees. Each subject was run once.
- **Outcome by the rules above: replicated.** Primary 0.583 / 0.571 / 0.627 / 0.539 for subjects 3 / 4 / 5 / 6, all p 0.001 (the smallest possible with 1000 draws), Holm 0.004; group 0.580 [0.572, 0.588], p 0.001; without subject 3 0.579, p 0.001.
  No control failed, in any subject or in the group.
- Secondary (group, Holm over six): beyond the tail 0.532, p 0.006; person 0.577, 0.006; animal 0.588, 0.006; occipital 0.571, 0.006; nonlinear eyes 0.580, 0.006; parabola 0.504, 0.30 (does not succeed). Ocular channels removed 0.577, p 0.001.
- Beyond the tail, against the simulated tail: +0.025 [0.017, 0.033] with gain up to 7, -0.008 [-0.016, 0.001] with gain up to 2. By amendment 5: **not decided by this simulation**.
- The late rank of the two simulated versions is identical because the late window does not see the early signal and the noise draws are the same.
