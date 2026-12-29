# 9. From watching to imagining, on PAIR

*29 December 2026, 20 people*

**In short.** A model trained while people watch a clip recognises the clip also while they replay it in their mind, but only just above chance: the mean rank is 0.509 [0.503, 0.515], and chance is 0.5. **We cannot say that this comes from imagination.** A trace of the video that stays in the EEG after watching would give the same result, and this dataset does not allow us to separate the two.

## The question

If we train a model on the EEG of a person who watches a video, does it work when the same person imagines that video with nothing on the screen?

## Why it matters

This is the central step of the project. Nobody can record a dream together with its true video, so a model for dreams must be trained while people are awake and watching, and then moved to a state in which the pictures come from inside.

## The data

PAIR (Fang et al., [arXiv 2610.13120](https://arxiv.org/abs/2610.13120)) has 20 people and 250 clips of 2 seconds, with 62 channels. In every trial the person watches a clip, waits for 2 seconds, and then replays it in the mind for 3 seconds. Every person was recorded three times with the same clips.

## The method

1. We describe the EEG in two ways: the average voltage, and the strength of the rhythms between 4 and 30 Hz (oscillations per second).
2. For each clip we build a template from two recordings of a person, using only the periods of watching.
3. We compare the imagination periods of the third recording with all the templates of the same block, and take the rank of the right clip among 47. Then we change the roles of the recordings.

So the EEG used in the test never comes from the recording used for the training. We do this for the four combinations of watching and imagining. The main measure, fixed in advance, was from watching to imagining, for the two descriptions of the EEG.

## The results

![From watching to imagining](figures/pair_viewing_to_imagery.png)

*Left: mean rank, one dot for each person, with the mean and the 95 % interval. Blue: strength of the rhythms. Orange: average voltage. The groups are, from left to right: watching to watching, imagining to imagining, watching to imagining (main, grey background), imagining to watching. Upper right: controls for the main measure. From top to bottom: main measure, only the last second of imagination, without the electrodes near the eyes, only the electrodes near the eyes, clips just before and after, same place in another block, mixed pairs. Lower right: real data (blue) and simulated passive trace (diamonds). Note that the axes on the right cover a very small range.*

| Trained on, tested on | Strength of the rhythms | Average voltage |
|---|---|---|
| Watching, watching | 0.558 [0.549, 0.568] | 0.508 |
| Imagining, imagining | 0.516 [0.508, 0.525] | 0.504 |
| **Watching, imagining (main)** | **0.509 [0.503, 0.515], p 0.005** | 0.502, p 0.23 |
| Imagining, watching | 0.509 [0.505, 0.514] | 0.502 |

The p values are corrected for the two main tests. Of the 20 people, 14 are above 0.5, but none is above chance alone after correction.

**Why it is not proof of imagination.** The person has just seen the clip. If a weak and passive trace of the video stays in the EEG for some seconds, the model finds it. We had planned a test for this: remove from the imagination period what the watching period of the same trial predicts. The effect survived the removal. But then we built artificial data that contain only a passive trace, and they also survived it (0.508 before and 0.508 after). So the test cannot see such a trace, and we withdrew the conclusion that it seemed to support.

One fact does not fit with the simplest passive trace. From imagining to imagining the real data give 0.516, while the artificial trace gives 0.501. But an after-effect with a different shape is still possible.

**Categories.** From watching to imagining, no category (for example "is there a person?") is recognised after correction.

## Controls

- Mixed pairs, repeated 40 times: 0.500.
- **Position.** The dataset uses the same order of clips in all the recordings. So a slow drift could look like recognition. The clips just before and after give 0.499, and the clips at the same place in the other blocks give 0.502. Both pass the rule fixed in advance.
- **Eyes.** The electrodes near the eyes alone give 0.502, and without them the result is 0.509. No eye tracking is published, so this control is not perfect.
- Artificial signals added to the EEG are found when they are there, and a drift alone gives chance.

## What this does not show

- It does not show that imagination was decoded.
- It does not show an effect that is useful in practice. A rank of 0.509 is almost chance.
- It says nothing about dreams.

A better experiment would separate the trace from imagination, for example by showing two clips and then telling the person with a signal which one to imagine.

## Mistakes and corrections

- **In our work.** The first simulation of the drift contained an error that made it score 1.0. It was corrected, and the analysis did not change. The test on the passive trace turned out to be blind, as explained above.
- **In the dataset.** Four of the published labels (person, face, colour and number of objects) are stored in the alphabetical order of the file names (1, 10, 100, 101 and so on), while the others are in the order of presentation. We verified this in two ways. After reordering, "person present" agrees completely with the five classes of human activity. And the EEG recorded while watching separates people and faces with the new order (area 0.536 and 0.552), but not with the published one (0.501 and 0.495). We use the reordered labels. This does not touch our main measure, which does not use labels.

## Code and rerun

- Protocol: [`notes/pair_transfer_protocol_2026-12-29.md`](../notes/pair_transfer_protocol_2026-12-29.md).
- Code and results: [`pair/`](../pair).
- Order: `download.py OUT_DIR` (about 8 GB), `inspect_data.py`, then `run_pair.py` with `features`, `leak`, `broken`, `synthetic`, `watch` and `recall`, then `summarise.py recall`, `explore.py trace`, `people.py`, `verify.py` and `figure_pair.py RESULTS_DIR OUT`.
