# 2. Finding the clip from the EEG alone, on CineBrain

*22 and 23 December 2026, subjects 1 and 2*

**In short. The result is negative.** From the EEG alone, the right clip is not found better than by chance: the mean rank is 0.510 in subject 1 and 0.505 in subject 2, where chance is 0.5. Later we found that our network had a design flaw, so this test was weaker than we thought. The linear model, which does not have the flaw, does not succeed either (0.517 in both subjects together).

> These tests used the CineBrain files as they were on 22 December 2026. The authors published corrected files the day after (see [page 1](01-cinebrain-data-check.md)), and we have not repeated the tests with them.

## The question

A person watches a TV series while the EEG is recorded. Given only four seconds of EEG, can we tell which clip the person was watching?

## Why it matters

This is the simplest form of "decoding what a person sees". If the right clip cannot be recognised among a list, there is no reason to try to generate a video from the same signal.

## The data

- **Subject 1:** released EEG, Season 9, with the start of the video corrected.
- **Subject 2:** raw EEG of Season 9, with only the artefact of the scanner removed, because the released file was not in time order. This makes it a near replication and not an exact one.
- Training on episodes 1 to 8 (2152 clips, 2.4 hours) and test on episodes 9 and 10 (538 clips).

## The method

1. Every clip becomes an embedding, computed from its frames with SigLIP 2.
2. An encoder (a small neural network) learns to turn the EEG into the embedding of the clip. We trained it five times with different random starts and averaged the results.
3. For each test clip we order the 269 clips of the same episode by how close they are to the prediction, and we take the rank of the right one.

We compare only clips of the same episode, because recognising the episode is easier and is not what we want to measure. All the choices (size of the network, filters, length of the training) were made on the training episodes and then frozen. After that the test was run once for each subject.

As a comparison we also used ridge regression, a simple linear model.

## The results

| Model | Subject 1 | Subject 2 | Both |
|---|---|---|---|
| Encoder (main measure) | 0.510 [0.443, 0.576], p 0.28 | 0.505 [0.433, 0.574], p 0.36 | 0.507 [0.443, 0.569], p 0.26 |
| Ridge regression | 0.517 [0.48, 0.55], p 0.12 | 0.516 [0.48, 0.56], p 0.22 | 0.517 |
| Position in the episode, **without EEG** | 0.576 | 0.576 | |
| Same encoder trained on the loudness of the sound | 0.568 | 0.564 | 0.566 [0.552, 0.580], p < 0.001 |

Among all the 538 test clips of subject 1, the right one is in the first five in 1.3 % of the cases, and chance is 0.9 %.

## Controls

- **Mixed pairs** in training give 0.501, as they should.
- **Loudness of the sound**: the same network finds the loudness of the sound in the EEG. This shows that the timing and the code work. It does not prove that the network reads brain activity, because small movements could follow the sound too.
- **Position in the episode**: without any EEG, knowing only how far we are in the episode gives 0.576, which is better than all our models. Any future result on this kind of data must be compared with this number, and mixing the EEG is not enough as a control.

## What this does not show

- It does not show that the EEG has no information about the clip. Our test would have seen an effect of about 0.53 to 0.55 in 80 % of the cases, and smaller effects are not excluded.
- It says nothing about fMRI, or about models trained on many more hours.
- We had planned a curve with 0.5, 1 and 2.4 hours of training, to see if more data help. We did not run it, because the full model did not pass its test.

## Mistakes and corrections

**The encoder lost the order in time.** It averaged its features over time before the last layer, so it could not use *when* something happened after the start of a clip. We found this one day later on another dataset, where the same network fails (0.519) and the repaired one works (0.862), see [page 5](05-eeg-moments-recognising-the-video.md).

We then tried the repaired version on the training episodes of CineBrain, with cross-validation. It changed almost nothing: 0.523 became 0.524 in subject 1, and 0.507 became 0.505 in subject 2. This check is exploratory, and we did not open the test episodes again. So the flaw was real, but repairing it does not rescue this result.

The test episodes of subjects 1 and 2 have now been used, and they must not be used to choose other models.

## Code and rerun

- Protocol for subject 2: [`notes/replication_protocol_2026-12-22.md`](../notes/replication_protocol_2026-12-22.md), part 2. For subject 1 the settings and the rule were frozen by `freeze_config.py`, and there is no separate protocol.
- Code: `prepare_eeg_s9.py`, `embed_siglip.py`, `train_encoder.py`, `train_ridge.py`, `freeze_config.py`, `final_test.py`, `final_test_sub02.py` and `combine_subjects.py` in [`scripts/`](../scripts). The settings that were tried are in [`configs/`](../configs).
- Jobs, in this order: `eeg_s9`, `siglip`, `ridge_cv`, `enc_sanity`, `enc_cv`, `final`, and for subject 2 `prep_s02_raw` and `final_s02_gpu` (all in [`jobs/`](../jobs)).
- The results of the final tests are on our server and are not in this repository. The check with the repaired encoder is in [`eeg_moments/results/cinebrain_fine.json`](../eeg_moments/results/cinebrain_fine.json).
