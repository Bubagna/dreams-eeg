# PAIR: does a decoder trained on watching work on mental replay? Protocol (29 Dec 2026)

Written after inspecting labels and array structure, before any true watch or recall decoding. Changes go to the log at the end with date and reason.

## Data
PAIR (Fang et al., arXiv 2610.13120), Hugging Face `skywalker-p/PAIR`, tag v1.0.0 (commit cfd6133d), 247 files, all SHA-256 digests match. 20 people x 3 recordings x 5 blocks x 50 trials; watch epoch 2 s, recall epoch 3 s
(starts 2 s after the video ends), 62 channels, 200 Hz.

## What the structure says (no EEG decoding so far)
1. **One clip order for all 60 recordings** (the release has one label table). Clip identity is therefore the same thing as position (block, trial). Anything that repeats with position looks like recognition of the clip.
   The previous clip is always the same too.
2. The categories are well mixed along the sequence: adjacent trials of the same class 4.9 % (20 classes; 4.7 % expected) and 24.5 % (4 classes; 24.8 %). Block and 4 classes are weakly associated (p 0.024), so label permutations stay inside blocks.
3. **Label error in the release**: human, face, colour and number are stored in text-sorted file order (1, 10, 100, 101, ...), while semantic class and optical flow are in presentation order. As released, "human present" is 0-80 % at random over the
   20 classes; after reordering (row j describes clip `sorted(range(250), key=lambda i: str(i+1))[j]`) it is 100 % in the five human-activity classes and 0 % in four of five landscape classes. Agreement with the 20 classes (z against shuffling) goes from
   0.7/1.1/2.2/0.8 to 23/32/10/12. We use the reordered attributes. The paper's results on these four attributes used the released order.
4. No duplicated trials, no flat channels, no missing values, arrays in volts, no per-trial normalisation. A few recordings have channels far above the rest (up to 0.2 V) and one participant (15) is dominated by a signal common to all channels.

## Pipeline (same for all directions, nothing tuned)
- Per recording: a channel whose median trial SD (either epoch) is more than 5 times, or less than 0.1 times, the median channel is set to zero; common average reference over the others.
- **Voltage family (V)**: mean in 0.1 s bins (20 watch, 30 recall). **Power family (P)**: log power in 4-8, 8-13, 13-30 Hz (FFT band-pass and Hilbert on the mirrored epoch), 0.5 s windows (4 watch, 6 recall). No label, no other epoch is used.
- Per recording, epoch type and channel: median removed, divided by the robust SD, clipped at 5. Then the slow trend over trials is removed inside each block (first 8 DCT components of 50 trials, periods longer than about 12 trials).
- **Train on two recordings, test on the third** (three turns, averaged). Template of a clip = mean of the two training epochs, whitened with the noise covariance of the training recordings (difference between the two recordings, both epoch types,
  shrinkage 0.1). This is a linear discriminant with one class per clip. The watch epoch of the tested trial is never used in training, nor is any other epoch of that recording.
- Similarity = correlation between whitened template and whitened test epoch over channels, for every pair of training and test window.
- **Timing**: imagery has no fixed onset. The primary uses the mean similarity over **all** pairs of windows, so nothing is chosen. Voltage at all times then means mostly the slow topography.
- **Score**: percentile rank of the true clip among the clips of the same block (46 others; the first 3 trials of each block are left out as tests and candidates because of block-onset effects). Chance 0.5.

## Primary measure
Clip identity, **watch to recall**, pooled over time, two co-primaries: V and P. Holm over the two.
Why identity and not category: it is the most sensitive question (is there anything clip-specific that both states share?), the data offer only 250 clips, and three recordings allow a clean separation of trials. Its weak point is the confound
with position, which is measured directly (controls a, b). Category decoding on held-out clips does not have this weakness and is the first secondary measure.
- **p value = the larger of two one-sided tests**: (1) sign flips of (score - 0.5) over the 20 participants, 20,000 draws; (2) permutation of the clips inside groups of 5 neighbouring trials (random offset), the same permutation in all participants, 10,000 draws.
  The second keeps position and the shared clip order in the null.
- 95 % interval: t over the 20 participants.
- Smallest visible effect: (2.093 + 0.861) x standard error over participants (80 % power at the strictest Holm step).

| Verdict (per family; the best family counts) | Rule |
|---|---|
| **Transfer** | corrected p < 0.05, lower end above 0.5, controls a-c pass |
| **No transfer seen** | not the above, and watch-to-watch in the same scheme succeeds |
| **Not informative** | watch-to-watch fails in the same scheme |
| **Not claimed** | a control fails |

"Transfer" does not mean imagery. If there is transfer, then:
| Checks T1 and T3 below | Reading |
|---|---|
| last second of recall succeeds, and transfer survives the removal of the same trial's watch epoch (both p < 0.05) | not explained by a decaying trace of the kind we can model; imagery is plausible, not proven |
| otherwise | compatible with a trace or after-effect of the video |

## Four directions
WW (positive control), RR, WR (primary), RW. Same scheme; p uncorrected and Holm over the eight cells (4 x V, P). For WW and RR also the "matched time" version (same window in training and test), as a reference of what evoked responses give.
If RR and WR are both at chance, recall epochs contain nothing clip-specific that this method can see, and the missing transfer is not evidence of a different code.

## Secondary (WR)
S1. **Categories on held-out clips.** Score of class c for a trial = mean similarity to the training templates of the clips in c minus the mean of the others, **the tested clip always left out** in all recordings. AUC per class, averaged.
    Targets: 20 classes, 4 classes, human, face (reordered), fast. Holm over 5 targets x 2 families. p: larger of sign flips (after subtracting the mean of the permutation null) and 5,000 label permutations inside blocks. Colour and number descriptive.
S2. **Time by time** matrix of identity, V and P: cluster mass over participants (t > 1.729), 5,000 sign flips of whole matrices, plus the maximum over the matrix under the clip permutations. A cluster counts as an indication, not as the verdict.
S3. **Templates from the other 19 people** (watch) tested on each person's recall: much less noisy templates. p as in the primary, Holm over V, P.

## Controls
a. **Position across blocks**: rank of the candidate with the same trial number in the other blocks. Fails if p < 0.05 and lower end above 0.5.
b. **Neighbours (drift)**: rank of the clips one trial before and after. Same rule. The full profile of lags -5..5 is shown.
c. **Broken pairs**: trials shuffled inside blocks, independently per recording, whole pipeline; must be at chance. Run before the true pairs.
d. **Leak check**: replacing the test recording by noise leaves templates and whitening bit-identical.
e. **Eyes (imperfect proxy; no eye tracking is released)**: FP1 FPZ FP2 AF3 AF4 F7 F8 alone; and these channels regressed out of the others and dropped. Posterior channels alone, descriptive. If the primary does not survive e, an ocular origin is said to be open.
f. **Synthetic signals** on broken pairs: (1) clip-specific topography, 0.2-0.8 s of watching, replayed for 0.5 s at a random time of recall; (2) the same as an alpha burst; (3) a strong position-locked slow drift and no clip signal, which must stay at chance.

## Trace or imagery (WR, both families)
T1. Last second of recall only (6-7 s after video onset). T2. Transfer in the three seconds of recall, slope over participants. T3. After subtracting from each recall epoch what a ridge (fitted on the two training recordings, penalty by cross-validation between them)
predicts from the **same trial's** whole watch epoch, V and P. It also removes imagery that goes together with the watch response, so failing T3 is not proof of a trace.
T4. First and second half of the watch epoch as training. T5. Watch epoch of the *next* trial scored for the previous clip (10-12 s after its onset): does a trace last that long?
Cannot be excluded in any case: slow activity with a clip-specific level that lasts more than 7 s, or a filter artefact of the 0.1 Hz high-pass (V only; P is insensitive), eye movements repeated from watching, verbal naming instead of a mental image.

## Order of work
1. Features. 2. Leak check, broken pairs, synthetic signals. 3. Watch epochs only: WW, and whether the clip order really is the same in every recording and block (each recording against the mean of the other people). A mismatch is corrected by an amendment before recall is opened.
4. Recall, all rows, once. 5. Independent recomputation from the saved similarity matrices. 6. Figure.
Code `~/dev/dreams/pair/`, results `~/dreams/runs/pair_transfer/`.

## Log
- 29 Dec, 14:53: protocol written (sha256 without log 5272f1a6), before features were computed. 14:54: features (1-3 channels set to zero in 24 recordings), leak check passed (jobs 1063), broken pairs at chance (job 1064).
- 15:00, synthetic signals (job 1065): voltage pattern of 0.1 median channel SD: WR 0.511 (p 0.001); 0.05: 0.506 (p 0.03). Alpha bursts of 0.2 SD: WR 0.511 (p 0.006); 0.1: 0.506 (p 0.03).
  The "drift only" case scored 1.0 because of a mistake in the simulation (two different random draws were subtracted, which left a clip-specific part). Corrected (job 1066): V 0.497, P 0.502, chance, also at 3 SD. The pipeline was not changed.
- Added for the false-alarm rate: broken pairs with 40 seeds (job 1067). WR: mean 0.500 in V and P, SD of the group mean 0.0025, p < 0.05 in 2.5 % and 5 % of the seeds.
- 15:04, watch epochs only (jobs 1068, 1070): positive control succeeds. WW pooled V 0.508 (p 0.011), P 0.558 (p 0.0001, 20 of 20 people); matched time V 0.532, P 0.555. Position control passes by the rule (P 0.504, lower end 0.4997).
  **Clip order is the same everywhere**: against templates of the other 19 people, all 60 recordings are above 0.54 in P, and every block fits its own template block best on average. No amendment needed.
  Held-out clips, WW P: 20 classes AUC 0.540, 4 classes 0.553, human 0.536, face 0.553, fast 0.541 (all p < 0.001).
  **The EEG confirms the corrected attribute order**: human 0.536 and face 0.553 reordered, 0.502 and 0.496 as released.
- `summarise.py` crashed once (job 1069, open files shared between processes); fixed by loading into memory, no change in the analysis.
- 15:08: recall opened (file OPEN_RECALL). No protocol change since the first version.
- 15:13, recall results read (jobs 1071, 1072; one run). Primary WR: P 0.5088 [0.5030, 0.5147], Holm p 0.005, controls a-c pass; V 0.5020, Holm p 0.23. T1 P 0.5066, p 0.035 (interval 0.4995-0.5137). T3 P 0.5084, p 0.004.
- **Exploratory additions, decided after seeing these results**, 15:20: (1) T3 removed only 0.4 % of the variance of recall, so passing it could be empty. Calibration (`explore.py trace`): real recall epochs with trials shuffled inside blocks (no clip information), plus g times the
  same trial's own normalised watch power (mean of the four windows), constant or decaying (time constant 2 s) over recall; g chosen so that WR equals the observed 0.509; then the same T1, T2, T3. If T3 leaves such a trace in place, T3 says nothing. (2) WR in P by band and by scalp region
  (temporal and frontal edge = muscle and eyes). (3) Trend removal with 4 and 16 components instead of 8. No verdict changes because of these.
- 15:17, exploratory additions finished (jobs 1073-1075) and headline numbers recomputed from the saved similarity matrices with separate code (`verify.py`): identical per person.
- **Verdict by the rule: transfer** (P only). The rule would add "not explained by a decaying trace of the kind we can model", because T1 (p 0.035) and T3 (p 0.004) succeed. **This second reading is withdrawn**: a simulated passive trace with the observed size
  (g 0.1) goes through T3 unchanged (0.508 before, 0.508 after), so T3 cannot detect it, and the interval of T1 touches chance (0.4995). Final wording: transfer seen, imagery and trace of the video not separated.
- Against a pure copy of the watch pattern: with the same WR, the simulated trace gives RR 0.501, the data 0.516 (difference 0.016 [0.007, 0.024]); WR does not fall over the three seconds (+0.001 per second [-0.003, 0.005]). An after-effect with its own topography is still possible.
- S1 (categories on held-out clips), WR: nothing after Holm (best: human, P, 0.514, p 0.017, Holm 0.17). S2: WR P one cluster (train 1.0-1.5 s, recall 1.5-3.0 s, p 0.018), not confirmed by the clip permutations of the maximum (p 0.07). S3: P 0.509, Holm 0.025, but its position
  control fails by a hair (0.5024 [0.50005, 0.5048], p 0.025), so it is **not claimed**.
- Single people, WR P: 14 of 20 above 0.5, 5 with own p < 0.05, none after Holm over the 20. Trend removal with 4 / 16 components: 0.510 / 0.507.
- Not done: T5 has no test of its own, it is read from the lags of WW P (clip before 0.488, clip after 0.487: symmetric, so no trace of the previous clip 10 s later).
