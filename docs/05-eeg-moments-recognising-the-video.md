# 5. Recognising a video from the EEG, on EEG Moments

*23 December 2026, subjects 1 and 2; the comparison with CineBrain was corrected on 30 December 2026*

**In short. This one works.** On a dataset with short, separate and repeated videos, a linear model finds the right video among 102 that it has never seen: the mean rank is 0.869 in subject 1 and 0.858 in subject 2 (chance 0.5). The right video is among the first five in 36 % and 30 % of the cases, against 5 % by chance. The network that we had used on CineBrain fails here too (0.519), because it had a design flaw. Almost all the information is in the first second after the video appears.

> **Correction.** We made this experiment to understand why we had failed on CineBrain. On 30 December 2026 we found a reason that we had not considered: our pairs of EEG and picture on CineBrain were wrong ([page 1](01-cinebrain-data-check.md)). The results on EEG Moments do not change. But they cannot be compared any more with those on CineBrain, so we removed the CineBrain rows from the two figures that had them, and we rewrote the comparison.

## The question

When we planned it, the question was: did we fail on CineBrain because of the data or because of our method? The part that this page can still answer is: does our method work on data with a clear timing?

## Why it matters

A method must first work where it is easy. If it fails also here, its negative results elsewhere say nothing about the EEG. This dataset is easier than a TV series, because the videos start suddenly after a blank screen, they are repeated many times, and there is no MRI scanner.

## The data

EEG Moments (Gifford et al., 2026, [doi 10.1038/s41597-026-08751-6](https://doi.org/10.1038/s41597-026-08751-6)) has 6 people, 127 channels, and 1102 videos of 3 seconds with sound. Each person saw 1000 training videos 6 times and 102 test videos 24 times. We used the files already cleaned by the authors.

We do not have the videos, because they must be requested separately under their own terms. So **the targets are the written descriptions of the videos** that come with the dataset: five sentences written by people and five written by a program for each video. We turned them into embeddings with the text part of SigLIP 2.

## The method

1. For each video we average the EEG over its repetitions, to reduce the noise.
2. Ridge regression learns to predict the embedding of the description from the EEG of the first second.
3. For each of the 102 test videos we order the 102 descriptions and take the rank of the right one.

We made all the choices on the training videos of subject 1. Then we ran the whole program once with mixed labels to find errors, and only after that we tested each subject once.

We also tested two encoders: the one from CineBrain with its settings unchanged, and a repaired one that keeps the order in time.

## The results

![Main results](figures/eeg_moments_result.png)

*Horizontal axis: mean rank of the right video (0.5 = chance, 1 = always first). Blue is subject 1 and orange is subject 2. The lines are 95 % intervals. "First encoder" is the network that we had used on CineBrain, with its settings unchanged.*

| Test on 102 new videos | Subject 1 | Subject 2 | Mean of the two |
|---|---|---|---|
| Positive control: EEG of one half of the sessions against the other half | 0.754 | 0.734 | 0.744 |
| Linear model (main) | 0.869 | 0.858 | 0.864 [0.837, 0.888], p 0.0001 |
| Encoder as on CineBrain (main) | 0.510 | 0.528 | 0.519 [0.465, 0.574], fails |
| Repaired encoder (secondary) | 0.867 | 0.857 | 0.862 |

**The flaw of the first encoder.** It averaged its features over time, so the last layer could not know when something had happened. The response to the start of a video is a sequence of waves within the first second, and most of its shape is lost in the average. When the last layer sees the sequence, the encoder is as good as the linear model. It is not better with 24 repetitions, and it is a little better with a single one (0.70 against 0.66).

![Repetitions and amount of data](figures/eeg_moments_amount_of_data.png)

*Mean of the two subjects; vertical axis: mean rank. Left: how many repetitions of the test video are averaged (blue linear model, green repaired encoder, orange encoder as on CineBrain). Right: number of training trials for the linear model, with 250, 500 or 1000 different videos (from light to dark blue).*

**What kind of data help.** For the linear model, with the same number of training trials, it is better to have more different videos than more repetitions: 0.82 for 1000 videos seen once, 0.78 for 500 seen twice, 0.76 for 250 seen four times. With the repaired encoder and 1000 trials it is the opposite by a small amount (difference -0.035).

**With fewer data.**

![Results with fewer data](figures/eeg_moments_fewer_data.png)

*Horizontal axis: mean rank. All the rows are EEG Moments. Upper group: all the data, with 24 viewings or one in the test. Lower group: only 2000 single trials for the training and one viewing in the test, for the linear model, the linear model without the first second, the linear model with the settings that we had used on CineBrain, and the first encoder.*

When we reduce EEG Moments to about the size of our CineBrain set, the linear model gives 0.68. If we also remove the first second it gives 0.53. A continuous film does not have these clear starts after a pause. So with a film of that length we would expect a small effect, and a test like ours on CineBrain needs an effect of about 0.53 to 0.55 to succeed in 80 % of the cases, even with the right pairs. This is an expectation and not a result.

**We withdraw the comparison with CineBrain.** In the first version of this page we used these numbers to say that the failure on CineBrain was not surprising. The pairs on CineBrain were wrong, and this alone can explain a result at chance. So we cannot say how much depends on the scanner, on the continuous film or on the amount of data.

## Controls

![Controls](figures/eeg_moments_controls.png)

*Horizontal axis: mean rank of the linear model. From top to bottom: all the EEG; mixed pairs in training; EEG before the video; only gaze and pupil; EEG without the part predicted by the eyes; 18 occipital electrodes; 18 frontal electrodes; without the first second; only the 32 videos without sound.*

- Mixed pairs give 0.50, and the EEG before the video is compatible with chance (0.51 and 0.54). One odd value: when we use the positive control on the EEG before the video, the mean is a little *below* chance, 0.456 [0.419, 0.495]. We have no explanation for it. It cannot create a false success, because it goes in the opposite direction.
- **Eyes.** Gaze and pupil alone give 0.65 and 0.67, so the eyes do carry information about the video. When we remove from the EEG the part that the eyes predict, the result is still 0.85 in both subjects.
- **Sound.** The videos have sound. We also trained on the videos with sound and tested on the 32 training videos without sound. The result is 0.66 and 0.61, with few videos and a wide interval that in subject 2 reaches chance. So the sound is probably not the whole explanation, but it may contribute.

## What this does not show

- It does not show that the model reads the meaning of the video. Brightness, colour or shapes can go together with the description. [Page 6](06-meaning-or-simple-features.md) tries to separate them, and mostly does not succeed.
- The high value needs 24 repetitions of the same video. With one viewing it is 0.66.
- Two people are not enough to speak about people in general.
- It says nothing about imagination and dreams, where no video appears on a screen.

## Mistakes and corrections

- The encoder used on CineBrain had the flaw described above. We had also checked that the repair does not change the result on the training episodes of CineBrain, but that check used the wrong pairs, so it is not valid (see [page 2](02-cinebrain-encoder.md)).
- The first version of this page explained the failure on CineBrain with the kind of data. The correction at the beginning of the page says why this does not hold.
- The published data about motion were different from what the protocol assumed, so that secondary target was changed before seeing any result with the EEG.

## Code and rerun

- Protocol: [`notes/eeg_moments_protocol_2026-12-23.md`](../notes/eeg_moments_protocol_2026-12-23.md).
- Code and results: [`eeg_moments/`](../eeg_moments), and [`eeg_moments/results/combined.json`](../eeg_moments/results/combined.json) for the numbers.
- Order: `download.py`, `prepare.py`, `targets.py`, `cv.py`, `enc_cv.py`, `freeze.py`, `scramble.py`, `final.py SUBJECT OUT_DIR`, `combine.py RESULTS_DIR`, `figures.py RESULTS_DIR FIGURE_DIR`, and `figures_en.py RESULTS_DIR FIGURE_DIR` for the two corrected figures. On our server each step runs with `sbatch jobs/cpu.sbatch SCRIPT ARGUMENTS`, or `jobs/gpu.sbatch` for the encoder.
- The frozen settings of the CineBrain encoder are read from `~/dreams/runs/encoder_final/frozen.json`, a file that is only on our server. The settings of this study are in [`eeg_moments/results/frozen.json`](../eeg_moments/results/frozen.json).
- In the results folder, `cinebrain_reference.json` and `cinebrain_fine.json` come from the wrong pairs on CineBrain, and we keep them only as a record.
- The test videos of subjects 1 and 2 have been used, so they must not be used to choose other models.
