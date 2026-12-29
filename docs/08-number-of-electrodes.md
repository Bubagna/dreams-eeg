# 8. How many electrodes are needed

*28 December 2026, six subjects*

**In short.** To recognise a video from the first second, 16 electrodes on the back of the head do almost as well as all 127: 0.728 against 0.734 (chance 0.5). With 8 electrodes on the back of the head the result is 0.709, about 90 % of the advantage over chance. The value 0.734 comes from a model that we added after seeing the first results, so this comparison is exploratory. The data had been cleaned using all the channels, so a real small headset would probably do worse.

## The question

How much do we lose with 64, 32, 16 or 8 electrodes, and is it better to spread them over the head or to put them all at the back?

## Why it matters

More electrodes cost more money and more preparation time, and they are uncomfortable for sleeping. This is useful to know before choosing a device.

## The data

EEG Moments, all six subjects, 1000 training videos, 200 candidates, cross-validation in five groups. We did not use the test videos.

The voltages are measured against one reference electrode. From the data it is almost certainly Fz, in the front, but the files do not say it.

## The method

We fixed the positions before seeing any result. The "spread" layouts follow commercial caps, and the "posterior" layouts take only the back of the head. The 8 posterior electrodes are O1, Oz, O2, PO7, PO3, POz, PO4 and PO8. For each layout we train everything again using only its channels.

We test two situations: the average of 3 to 6 viewings of the same video, and a single viewing.

We called a layout "enough" if it loses surely less than 10 % of the advantage over chance.

## The results

![Number of electrodes](figures/number_of_electrodes.png)

*Vertical axis: mean rank. Horizontal axis: number of electrodes. Left: average of 3 to 6 viewings; right: a single viewing. Orange: spread over the whole head. Blue: back of the head. Grey: 20 groups chosen at random. Black diamond: all 127 with the same model. White diamond: all 127 with the model that can give more weight to the back of the head, added later. The light band is a loss below 10 %. The drawings show the positions, and the cross is the reference electrode.*

| Electrodes, first second | Average of viewings | Single viewing |
|---|---|---|
| 127, same model as the others | 0.707 | 0.611 |
| 127, better model (exploratory) | 0.734 | 0.632 |
| 64 posterior | 0.728 | 0.626 |
| 32 posterior | 0.729 | 0.629 |
| 16 posterior | 0.728 | 0.630 |
| 8 posterior | 0.709 | 0.620 |
| 64 spread | 0.716 | 0.617 |
| 32 spread | 0.716 | 0.617 |
| 16 spread | 0.690 | 0.603 |
| 8 spread | 0.695 | 0.608 |

**Rule fixed in advance.** Compared with the 127 channels and the same model, all the posterior layouts are enough, and among the spread ones 64 and 32 are enough. With the same number of electrodes the back of the head is better, in every one of the six people.

**Why we added a second model.** Some small layouts were better than the full set. This cannot be because more channels contain less information. The reason is that our model gave the same importance to every channel, so the noisy ones did damage. So 0.707 was a weak reference. We added a model that can give more weight to the back of the head, and it reaches 0.734 with all the channels. Against this one, 16 posterior electrodes are still enough, but **8 are not**: they lose about 10 %.

**Repetitions count more than electrodes.** One viewing instead of 3 to 6 costs about 0.10. Going from 127 to 8 posterior electrodes costs about 0.025.

**After the first second** (secondary) the electrodes count more. All the channels give 0.576. With 64 posterior ones the result is 0.578, but with 16 or 8 spread electrodes between 38 % and 53 % of the small effect is lost, depending on the model and on the number of viewings. For the average of viewings and against the better model, 16 posterior electrodes are undecided and 8 lose about 17 %.

## Controls

- With all the channels we get the same numbers as in the previous experiments.
- Mixed pairs are at chance, and data from the excluded channels or from the test videos do not enter the model.
- With another reference (the average of the channels used), some verdicts become "undecided": the 8 posterior electrodes for the average of viewings, and the 16 and 8 spread electrodes. For small layouts the verdict therefore depends on the reference.

## What this does not show

- The authors cleaned the data using all the channels, for example to remove blinks. A real cap with 8 electrodes cannot do this, so our numbers for small layouts are too good.
- It says nothing about sleep, imagination, dry electrodes or cheap amplifiers.
- We tested only linear models. A larger network might use more channels better.

## Mistakes and corrections

- The weak reference described above. The second model is exploratory because we added it after the results.
- Two counts of shared channels in the protocol were wrong. They were corrected before the results, and the layouts did not change.

## Code and rerun

- Protocol: [`notes/eeg_moments_electrodes_protocol_2026-12-28.md`](../notes/eeg_moments_electrodes_protocol_2026-12-28.md).
- Code and results: [`eeg_moments/electrodes/`](../eeg_moments/electrodes), with a readable [summary](../eeg_moments/electrodes/results/summary.txt) and the [summary of the second model](../eeg_moments/electrodes/results/summary_twopart.txt).
- Order: `check_elec.py`, `run_elec.py SUBJECT OUT_DIR N_PROC dry`, `run_elec.py SUBJECT OUT_DIR N_PROC`, `summarise_elec.py`, `verify_elec.py`, `twopart.py`, `summarise_twopart.py`, `verify_twopart.py`, `figure_elec.py`.
