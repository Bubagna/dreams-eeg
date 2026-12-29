# EEG Moments: how many electrodes, and where? Protocol (28 Dec 2026)

Written before any decoding result with a reduced set of channels chosen for this study. Changes are added at the end with date and reason.

## What was already seen
Every result so far used the full set of 127 channels, plus, in the late window only, groups of 18 occipital, 18 frontal and 16-18 temporal channels (group of subjects 3-6: 0.571, 0.505, 0.524, full set 0.580). So for the late window it is
already known that occipital channels do almost as well as all of them. No reduced set was ever tried in the first second, nor with single viewings. Full set, first second: 0.697, 0.723 (subjects 1, 2), 0.705 (mean of 3-6).
Looked at today before writing: channel names, standard deviation of every channel, the authors' preprocessing code (github.com/gifale95/EMD). No decoding.

## Question
How much recognition of the video is lost with 64, 32, 16 and 8 electrodes, and does a posterior placement make up for a lower count?

## Data
Subjects 1-6 of OpenNeuro ds008257, the 1000 training videos only, 3-6 kept repetitions. Trials of the 102 test videos are dropped when the arrays are loaded (subjects 1, 2) or were never converted (3-6). Only trials with eye data, as in the earlier runs.

## Reference
The published channels are **not** average-referenced. Fz is the only 10-20 site missing from the 127 names; the SD of a channel grows with its distance from Fz (correlation 0.98; FCz 0.89, AFz 0.92, Cz 0.57), the quietest channels are the four around Fz, the mean over
channels is large (SD about 70 % of that of one channel), and the authors' code contains no re-referencing. So the data are "channel minus Fz", with one physical reference electrode.
- **Primary: the published reference.** A layout of n channels is then n recording electrodes plus one reference electrode at Fz, which is what an amplifier with n inputs and one reference records. No dropped channel enters through the reference.
- **Sensitivity: average of the retained channels**, subtracted sample by sample before any other step, for every layout and for the full set. It removes everything that is common to the retained channels and one dimension out of n, which matters most at 8.
What the authors' cleaning brings in from dropped channels cannot be undone: ICA (blink components, 20 components from all channels) and autoreject (bad channels interpolated from neighbours, trials rejected on all channels).

## Layouts (fixed by position)
"Spread" follows the published BioSemi caps with 64, 32 and 16 electrodes and, for 8, the default 10-20 montage of the OpenBCI Cyton board (which also uses the ADS1299). Three sites of these caps do not exist in the data and are replaced by the nearest free channel
(standard 10-05 positions): Fz -> AFF1h, Fpz -> AFp1, Iz -> OI1h.
- **spread 64**: Fp1 AF7 AF3 F1 F3 F5 F7 FT7 FC5 FC3 FC1 C1 C3 C5 T7 TP7 CP5 CP3 CP1 P1 P3 P5 P7 P9 PO7 PO3 O1 OI1h Oz POz Pz CPz AFp1 Fp2 AF8 AF4 AFz AFF1h F2 F4 F6 F8 FT8 FC6 FC4 FC2 FCz Cz C2 C4 C6 T8 TP8 CP6 CP4 CP2 P2 P4 P6 P8 P10 PO8 PO4 O2
- **spread 32**: Fp1 AF3 F7 F3 FC1 FC5 T7 C3 CP1 CP5 P7 P3 Pz PO3 O1 Oz O2 PO4 P4 P8 CP6 CP2 C4 T8 FC6 FC2 F4 F8 AF4 Fp2 AFF1h Cz
- **spread 16**: Fp1 Fp2 F3 AFF1h F4 T7 C3 Cz C4 T8 P3 Pz P4 O1 Oz O2
- **spread 8**: Fp1 Fp2 C3 C4 P7 P8 O1 O2
"Posterior", every set contained in the next one:
- **posterior 8**: O1 Oz O2 PO7 PO3 POz PO4 PO8
- **posterior 16**: + PO9 PO10 P7 P3 P1 P2 P4 P8
- **posterior 32**: + O9 O10 OI1h OI2h POO1 POO2 POO9h POO10h PPO1h PPO2h PPO5h PPO6h PPO9h PPO10h P5 P6 (= all 35 channels from the P row backwards, without Pz, P9, P10)
- **posterior 64**: every channel from the CCP/TTP row backwards = the 35 above + CPP1h-6h TPP7h-10h + CPz CP1-CP6 TP7-TP10 + CCP1h-6h TTP7h TTP8h
At 64 the two layouts share 27 channels (P7 row and CP row, see the log for the exact count); "spread 64" has twice the distance between neighbours but contains 17 of the 35 channels from the P row backwards. The comparison at 64 is therefore half a comparison of density.
**Random subsets**: 20 draws per count, uniform over the 127 channels, seed 2026, the same in all subjects. Reference only, no test.
No channel is selected with decoding results. No data-driven selection is made.

## Windows and conditions
Primary window 0-1.0 s, eyes removed (this is the version that gave the numbers above). Secondary window 1.0-2.9 s, eyes removed, slow part kept, as in the replication. 50 ms bins, all settings from `sem.py`.
- **Averaged**: held-out EEG = mean of all kept repetitions of the video (3-6).
- **Single viewing**: the *same training* (each training video is the mean of its repetitions), but the held-out EEG is one trial. No trial has to be picked: every kept trial of a held-out video is decoded alone against the same 200 candidates and the percentile ranks are
  averaged per video. This is the expected rank after one viewing. alpha is chosen again for this condition, with single trials of the inner held-out videos. So: many repeated recordings for training, one viewing at use.

Every step is refitted on the retained channels and the training trials of the fold: z-score, channel whitening, eye removal (single trials, then averages), ridge, alpha. The second eye step, fitted on averages, is a linear map, so it is applied to single trials with their own eye signals; their mean equals
the averaged version. Five folds x five partitions (seeds 100-104), 200 candidates, SigLIP 2 text targets, percentile rank (chance 0.5), mean over partitions per video.

## Measures and tests
Group = mean over the six subjects of the rank of each video. Subjects 1 and 2 are included: nothing here was selected on them. Bootstrap over videos (10,000, the same videos in all subjects, layouts and conditions, so everything is paired). Correction for
multiple comparisons: simultaneous 95 % intervals (estimate +- c x SE, c = 95 % quantile of the largest |t| in the family over the bootstrap).
- **Family A (primary)**, first second: layout minus full set, 8 layouts x 2 conditions = 16 comparisons.
- **Family B (primary)**, first second: posterior minus spread at equal count, 4 x 2 = 8 comparisons.
- The same two families in the late window are secondary, corrected separately.
- Per subject: the same differences with uncorrected 95 % intervals, as a description of consistency.
- Smallest difference that could have been seen (80 % power) = (c + 0.84) x SE.
The bootstrap says how sure we are for these six people. For a new person: 95 % t interval over the six subject values (5 degrees of freedom).

**What counts as small or large.** With E = rank - 0.5, "kept" = E(layout) / E(full).
- **Negligible loss**: less than 10 % of E(full), for averaged viewings about 0.02 of rank, the size of the differences between one subject and another (SD 0.016).
- **Relevant loss**: more than 25 % of E(full), about 0.05.
Tested as linear contrasts, E(layout) - 0.9 E(full) and E(layout) - 0.75 E(full), each family of 16 with simultaneous intervals.

| Verdict | Rule |
|---|---|
| **Enough** | lower end of the first contrast > 0, both simultaneous interval (videos) and t interval (subjects) |
| **Relevant loss** | upper end of the second contrast < 0, both intervals |
| **Loss, size in between** | not the above, and the simultaneous interval of layout minus full is below 0 |
| **Undecided** | everything else |
"Enough electrodes" for a placement = smallest count that is "enough" together with all larger counts. Reported for each condition; the overall answer is the stricter one. A p value above 0.05 is never read as "no loss".
If the full set itself is not above chance in a window and condition (lower end > 0.5), no verdict is given there.

## Controls
1. **Reproduction**: full set, published reference, averaged, must give the earlier numbers of each subject in both windows (tolerance 0.001), otherwise stop.
2. **Dropped channels**: replacing all dropped channels with noise must leave the features of every layout bit-identical, both references.
3. **Train/test leak**: replacing EEG, eye signals and targets of the held-out videos with noise must leave the training features bit-identical, for 8- and 64-channel layouts and the full set.
4. **Broken pairs**: 200 permutations of the pairing inside fold and quarter, whole ridge refitted (alpha included), for the full set, spread 8, posterior 8, spread 64 and posterior 64, both windows and conditions, partition 0. The mean of the null must lie in 0.49-0.51 in each case (mean of the six subjects) or nothing is claimed for that case.
5. The whole code runs first on shuffled targets (one partition).
6. Sensitivity to the reference: all verdicts are recomputed with the average of the retained channels. If a verdict changes, both are reported.

## Order
Code and controls 2, 3, 5; then the true pairs once per subject; control 1 before anything else is read; summary; independent recomputation from saved scores; figure.
Code `~/dev/dreams/eeg_moments/electrodes/`, results `~/dreams/runs/eeg_moments_electrodes/`.

## Known limits
Cleaning used all channels, so small layouts look better than a real small headset. Lab equipment with gel, awake people, videos on a screen with sound. Nothing here measures sleep, imagery, dry electrodes or the noise of another amplifier. One linear model.

## Log
- 28 Dec 2026, 01:28: protocol written before any run (sha256 of that version starts with 48626019). Code written before the first run.
- 01:30-01:33: controls 2 and 3 passed for subjects 1, 3 and 6 (jobs 1038, 1040, 1041): features of the full set identical to `Subject.features` of the earlier runs, dropped channels and held-out videos do not enter.
  Correction of two counts guessed in the text above: the two layouts of 64 share **29** channels (not 27), and spread 64 contains **20** of the 35 channels from the P row backwards (not 17). The channel lists were right and do not change.
- 01:31, 01:35: whole code on shuffled targets for subjects 3 and 5 (jobs 1039, 1042): everything between 0.476 and 0.527 with one partition (SD of the null about 0.010), null means 0.495-0.504.
- 01:37: true pairs of all six subjects submitted. No result on true pairs seen before this line. `summarise_elec.py` was written before the results as well.
- 02:57: all six subjects finished (jobs 1043-1048), each run once. 02:58: `summarise_elec.py` (job 1049), first look at true pairs. Control 1 passed (largest difference from the earlier numbers 0.00005), control 4 passed (all null means 0.4999-0.5007).
- **Outcome by the rules above, first second, published reference.** Posterior: "enough" at 64, 32, 16 and 8 in both conditions. Spread: "enough" at 64 and 32; at 16 "loss, size in between"; at 8 "loss, size in between" (averaged) and "undecided" (single). Posterior above spread at
  every count. With the average of the retained channels posterior 8 averaged becomes "undecided" (the interval over subjects), single stays "enough".

## Amendment 1, 28 Dec 2026, 02:59, after the results above. Everything below is exploratory
Reason: several reduced layouts are *better* than the full set (posterior 16-64 by 0.02). More channels cannot contain less information, so the full set is held back by our model: one ridge gives all channels the same prior weight, and channels that carry mostly noise cost something.
"Enough" was therefore measured against a weak reference, and for the choice between 64 and 128 channels the question is what the additional channels give to a model that is allowed to favour the back of the head. Fixed now, before running it:
- **Two-part ridge**: kernel = K(region) / n(region) + lambda x K(all channels of the layout) / n(all), region = the channels of the layout among the 35 from the P row backwards (fixed before any result as the core of "posterior"). Both parts are computed by the same pipeline on
  their own channels. lambda in 0, 0.1, 0.3, 1, 3 and alpha are chosen together in the inner folds, separately for averaged and single. lambda = 0 is the region alone.
- Layouts: full 127, spread 64, 32, 16, 8, posterior 64. Posterior 32, 16 and 8 lie inside the region, so their earlier values are used. Published reference, both windows, both conditions, same folds.
- The new reference is the two-part full set. Differences, "kept", intervals and verdict rules as before, in a family of 8 layouts x 2 conditions, labelled exploratory. Also reported: two-part full set minus the original one.
Code `twopart.py`, `summarise_twopart.py`.

## Log, continued
- 02:59: `verify_elec.py` (job 1050) agrees with `summary.json`. For single viewings the matrices of partition 0 give the same trial ranks except for ties created by rounding to single precision (at most half a rank, 0.0025 for one trial).
- 03:01-03:20: two-part ridge, shuffled targets on subject 3 at chance (job 1051), then the six subjects once each (jobs 1052-1057); summary job 1058, separate recomputation job 1059 (agrees).
- **Outcome of amendment 1 (exploratory), first second.** Two-part full set 0.734 averaged, 0.632 single (+0.027, +0.021 over the single ridge). Against it: spread 64 -0.000 / +0.002, posterior 64 -0.000 / +0.000, posterior 32 -0.005 / -0.003, posterior 16 -0.006 / -0.002, spread 32 -0.012 / -0.005: all "enough".
  Posterior 8 -0.025 / -0.012 (kept 0.89 / 0.91), spread 8 -0.039 / -0.023, spread 16 -0.040 / -0.026: "loss, size in between". So "8 posterior electrodes are enough", true against the single ridge, does **not** hold against the better model.
- Not done: average-reference version of the two-part ridge, broken-pair permutations of the two-part ridge (only the one run on shuffled targets), repair of the noisy channels of subject 6 (C1, P6, Fp2, AF8 in sessions 1 or 6), data-driven selection of channels.
- The top-10 rates in `top10.json` are a description added after the results.
