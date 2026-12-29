# 5. Recognising a video from the EEG, on EEG Moments

*23 December 2026, subjects 1 and 2*

**In short. This one works.** On a dataset with short, separate and repeated videos, a linear model finds the right video among 102 that it has never seen: the mean rank is 0.869 in subject 1 and 0.858 in subject 2 (chance 0.5). The right video is among the first five in 36 % and 30 % of the cases, against 5 % by chance. The network that we had used on CineBrain fails here too (0.519), because it had a design flaw. Almost all the information is in the first second after the video appears.

## The question

Did we fail on CineBrain because of the data or because of our method?

## Why it matters

If the method fails also on clean data, the negative result on CineBrain says nothing about the EEG. This dataset is easier, because the videos start suddenly after a blank screen, they are repeated many times, and there is no MRI scanner.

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

*Horizontal axis: mean rank of the right video (0.5 = chance, 1 = always first). Blue is subject 1 and orange is subject 2. The lines are 95 % intervals. Upper group, EEG Moments, from top to bottom: same video in two halves of the recording, linear model, encoder as on CineBrain, repaired encoder. Lower group, CineBrain: linear model and encoder.*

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

**Comparison with CineBrain.**

![Comparison with CineBrain](figures/eeg_moments_vs_cinebrain.png)

*Horizontal axis: mean rank. Upper group: all the data of EEG Moments, with 24 repetitions or one in the test. Middle group: EEG Moments reduced to 2000 single trials and one trial in the test, for the linear model, the linear model without the first second, the linear model with the settings of CineBrain, and the encoder as on CineBrain. Lower group: CineBrain.*

When we reduce EEG Moments to the size of our CineBrain set, the linear model gives 0.68. If we also remove the first second it gives 0.53. A continuous film does not have these clear starts after a pause, and on CineBrain our test could not have seen an effect of 0.53 reliably. So the failure on CineBrain is not surprising. We did not isolate a single cause, because the scanner, the cuts and the similarity between clips are different too.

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

- The encoder used on CineBrain had the flaw described above. We checked on the training episodes of CineBrain that the repair does not change that result (see [page 2](02-cinebrain-encoder.md)).
- The published data about motion were different from what the protocol assumed, so that secondary target was changed before seeing any result with the EEG.

## Code and rerun

- Protocol: [`notes/eeg_moments_protocol_2026-12-23.md`](../notes/eeg_moments_protocol_2026-12-23.md).
- Code and results: [`eeg_moments/`](../eeg_moments), and [`eeg_moments/results/combined.json`](../eeg_moments/results/combined.json) for the numbers.
- Order: `download.py`, `prepare.py`, `targets.py`, `cv.py`, `enc_cv.py`, `freeze.py`, `scramble.py`, `final.py SUBJECT OUT_DIR`, `combine.py RESULTS_DIR`, `figures.py RESULTS_DIR FIGURE_DIR`. On our server each step runs with `sbatch jobs/cpu.sbatch SCRIPT ARGUMENTS`, or `jobs/gpu.sbatch` for the encoder.
- The frozen settings of the CineBrain encoder are read from `~/dreams/runs/encoder_final/frozen.json`, a file that is only on our server. The settings of this study are in [`eeg_moments/results/frozen.json`](../eeg_moments/results/frozen.json).
- The test videos of subjects 1 and 2 have been used, so they must not be used to choose other models.
