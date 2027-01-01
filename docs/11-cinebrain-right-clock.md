# 11. CineBrain again, with the right clock

*30 December 2026 to 1 January 2027, subjects 1, 2 and 6, training episodes only*

**In short. Undecided for the clips, clear for the cuts.** We repeated our tests on CineBrain after correcting the times of the pictures ([page 1](01-cinebrain-data-check.md)). The moments when the picture changes can now be read in the EEG, and they could not with the old times. Recognising *which* clip the person was watching is another matter. A linear model does not do it. A small neural network gets a mean rank of 0.513, where 0.5 is chance, and this is too close to chance to call it a result. Even if it is real, it is far too small to be useful.

## The question

In our first tests the pictures and the EEG were paired wrongly for most of each episode. With the right pairs, can we tell from the EEG which clip a person was watching, better than by chance?

## Why it matters

The first negative results ([page 2](02-cinebrain-encoder.md) and [page 3](03-cinebrain-shot-cuts.md)) were not valid, so we did not know whether CineBrain is useful for decoding video. The answer also helps to design new recordings.

## The data

Episodes 1 to 8 of Season 9 of the series, about 2.4 hours for each person, for the three people who watched them (subjects 1, 2 and 6). Each episode has 269 clips that we can use. The EEG was recorded inside an MRI scanner, and we cleaned it. We used the corrected files for subject 1 and the raw files for the other two. **The two test episodes, 9 and 10, were not opened.**

**The two clocks.** Each video clip starts 95 film frames after the one before, which is 3.96 seconds. The EEG and the sound move by 4 seconds. With the old clock, which used 4 seconds for everything, the pictures were late by 4 seconds after 7 minutes and by 10 seconds at the end.

## The method

1. Each episode in turn is left out. The models learn from the other seven, and their settings are chosen inside those seven.
2. For each clip of the episode left out, the model orders the 269 clips of that episode from the EEG. We take the rank of the right one: 1 is always first, 0.5 is chance.
3. We compared two models. The **linear** one is a ridge regression that keeps the time course of the EEG. The **network** is the repaired encoder of [page 5](05-eeg-moments-recognising-the-video.md).
4. Knowing only the position in the episode can give 0.555 to 0.578 without any EEG. So we removed the average picture at each position, and we also computed the rank among nearby clips only.
5. For the cuts we repeated the two measures of page 3 with the right times.

The measures and the rule for the verdict were written down before. "Seen" needed a p below 0.05 after the correction for two models, the same among nearby clips, and a higher score than with the old clock. "Not seen" needed both models above 0.05. Anything else is "undecided".

## The results

![The clips and the cuts with the right clock](figures/cinebrain_right_clock.png)

*Left: mean rank of the right clip for the three people together, with the corrected 95 % interval and p, and for each person (empty circles). Top right: strength of the response to the cuts when the clips are placed at different distances; the peak is at 95 frames. Bottom right: rank for the network when the EEG is paired with a clip that comes earlier or later.*

**The clips**

| | Mean rank | Corrected p |
|---|---|---|
| Linear, right clock | 0.497 [0.486, 0.507] | 0.76 |
| Linear, old clock | 0.493 [0.482, 0.504] | 0.92 |
| Network, right clock | 0.513 [0.498, 0.528] | 0.043, and 0.087 for two models |
| Network, old clock | 0.509 [0.494, 0.524] | 0.11 |
| Network, right clock, sound removed from the EEG | 0.515 [0.500, 0.530] | 0.023 |

**By the rule, the verdict is "undecided".**

- *For a real effect:* among nearby clips the p is 0.009, the sound does not explain the score, and a second program gives 0.516.
- *Against:* after the correction for two models the p is above 0.05, no person passes alone (p 0.06, 0.34 and 0.14), the linear model sees nothing, and the right clock is not significantly better than the old one (difference 0.004, p 0.29 with a test that is if anything too generous).

**The cuts.** With the right times both measures are clear.

| | Old times | Right times |
|---|---|---|
| Response over the visual areas that repeats across episodes | p 0.67 | p 0.0001 (subjects 1 and 6; not in subject 2, p 0.42) |
| Model on the back of the head, correlation with the cuts, sound removed | 0.0055 after correcting an error (see below) | 0.0345, p 0.0009, above zero in 23 of 24 recordings |

If we try other distances between the clips, the response appears only within about 0.05 frames of 95. This confirms the new clock with the EEG itself, and not only with the sound.

**When the picture changes** (exploratory, added after the first results). If the linear model must recognise a clip only from *when* its picture changes, and not from what it shows, it gets 0.530 [0.519, 0.541] with the sound removed, p < 0.001. With the old clock it gets 0.505, p 0.23. So the EEG follows the rhythm of the film much better than its content.

## Controls

- **Positive control.** The linear model recognises the loudness of the sound: 0.523, p < 0.001. So the recordings and the code work.
- **Artificial signals.** We added to the EEG a response to the pictures that the linear model can learn. With only 0.03 % of the variance of the EEG, the score was 0.523 to 0.534 in six runs out of six. A real response of a more complicated form could still be missed.
- **Sensitivity.** In 80 % of the cases we would see a score of 0.514 with the linear model and 0.518 with the network, or 0.520 after the correction for two models.
- **More data.** Five more episodes for subjects 1 and 2 did not help the linear model (0.493 before, 0.4995 after).
- **Second program.** The main number of both models was computed again with separate code: 0.494 for the linear model and 0.516 for the network. The single people change more than the mean. The test of the cuts and the correction of the p values were not computed again in this way.

## What this does not show

- It does not show that the network recognises the clips, and it does not show that it cannot.
- It does not show that the response to the cuts comes from the visual areas. The eyes also move after a cut, and the movements of the eyes were not used here.
- It does not show that the published models for CineBrain work or do not work.
- It says nothing about imagination, sleep and dreams.

## Mistakes and corrections

- **Our test of chance was too generous.** We compared the score with the scores after moving the tested episode in time, without training again. A chance resemblance between two episodes then counts twice, and the test does not know it. We noticed it because the control with *no* artificial signal gave p below 0.05 in three runs of six. So we moved the EEG before the training and trained everything again, 60 times for the linear model and 40 for the network. The real spread was 1.47 and 1.17 times larger. With the first test the network had p 0.0056 and the verdict would have been "seen". We wrote how to correct it before running it, but after seeing the main result.
- **The small effect that page 3 called "confirmed" was mostly an error in our code.** With the old times, 11 cuts fell after the end of the recordings, and the code placed them all on the last sample, as one large false event. Without them the correlation for the three people goes from 0.0127 to 0.0055, and in subject 6 the p goes from 0.0019 to 0.057. With the right times no cut falls outside.
- The pictures seem to reach the eyes 0.1 to 0.3 seconds before the corrected clock says. We do not know why. A wider window for the linear model, added for this reason, did not change its result (0.502, p 0.40).

## Code and rerun

- Protocol, with all the changes and their dates: [`notes/cinebrain_right_clock_protocol_2026-12-30.md`](../notes/cinebrain_right_clock_protocol_2026-12-30.md).
- Code: [`cinebrain_clock/`](../cinebrain_clock). Results: [`cinebrain_clock/results/`](../cinebrain_clock/results); the corrected values are in `corrected.json`.
- Order: `prepare.py`, `baseline.py`, `ridge.py control`, `ridge.py main`, `ridge.py sound`, `ridge.py more`, `encoder.py control`, `encoder.py main`, `encoder.py sound`, `cuts.py old`, `cuts.py new`, `cuts_edge.py`, `timing.py`, `follow.py MODE`, `inject.py SEED` (0 to 5), `second.py 95`, `second_encoder.py 95`, `null.py ridge 0 60`, `null.py encoder -1 40`, `corrected.py RESULTS_DIR` and `figure.py RESULTS_DIR en OUT_FILE`.
- The network needs a graphics processor. The 40 repetitions of the network took about nine hours on our machine.
