# 10. A model that starts from other people

*29 and 30 December 2026, six people*

**In short. This one works, on these data.** A model that has already learned from five other people needs much less recording time from a new person. With 10 minutes of the new person it recognises videos as well as a model that starts from zero with about 55 minutes [46, 67]. The advantage is large in the first hour and small after a few hours. **The main limit: all six people used the same cap, in the same laboratory, and watched the same films.** So these numbers are closer to a maximum. With another device the gain can be much smaller, and we have not tested it. The result is about watching videos, and says nothing about imagination or dreams.

## The question

A new person arrives and we record a few minutes of EEG while the person watches videos. Does it help to start from a model trained on other people, and how many minutes does it save?

## Why it matters

Recording is slow and tiring, and every head is different: the electrodes do not sit in the same place, and the shape of the brain changes the signal. If a model had to start from zero for each person, every new person would need hours before anything could be recognised.

## The data

EEG Moments ([page 5](05-eeg-moments-recognising-the-video.md)): six people, 127 channels, about 7 hours for each person, 1000 videos of 3 seconds seen up to 6 times. We used only the 1000 training videos and never the 102 test videos. As before, the targets are the written descriptions of the videos, turned into embeddings.

As a second test we used PAIR ([page 9](09-pair-viewing-to-imagery.md)), with 20 people, another laboratory and another cap.

## The method

1. Each person in turn is "the new one", and the other five are "the others".
2. We take away 200 videos **from everybody**, and we use them only for the test. So nobody in the training has seen the videos that the model must recognise.
3. The model receives a certain amount of EEG of the new person: 0, 10, 30, 60, 120 or 240 minutes, or everything. We count 5.75 seconds for each trial that was kept, with the pause included. Breaks and the time to put on the cap are not counted.
4. For each of the 200 videos we order the 200 descriptions and take the rank of the right one. We repeat with five different groups of 200 videos.

We compared four models:

| | Only the data of the new person | Data of the new person and of the other five |
|---|---|---|
| **Linear** (ridge regression) | from zero | trained on all six together, with a weight for the others |
| **Network** (the repaired encoder of page 5) | from zero | trained on the others, then adapted to the new person |

The settings of each model were chosen by letting the *other* people play the new one. The new person and the test videos never took part in the choice. The comparisons, the controls and the rule for the verdict were written down before.

## The results

![Score and minutes saved](figures/cross_person_minutes.png)

*Left: mean rank of the right video among 200 (vertical axis, 0.5 = chance) against the minutes recorded from the new person. Blue: with the other five people. Orange: only the data of the new person. Full lines: linear model. Dashed lines: network. Right: for the linear model, the minutes with the help of the others (blue) and the minutes that a model needs from zero for the same score (orange, with the 95 % interval).*

| Minutes of the new person | Linear, own data only | Linear, with the others | Gain | Same score from zero needs |
|---|---|---|---|---|
| 0 | 0.5 (cannot know anything) | 0.626 | | |
| 10 | 0.576 | 0.690 | 0.114 [0.095, 0.133] | 55 minutes [46, 67] |
| 30 | 0.645 | 0.709 | 0.064 [0.054, 0.075] | 78 minutes [65, 95] |
| 60 | 0.697 | 0.728 | 0.031 [0.024, 0.038] | 116 minutes [99, 142] |
| 120 | 0.729 | 0.746 | 0.017 [0.013, 0.021] | 198 minutes [172, 231] |
| 240 | 0.753 | 0.763 | 0.011 [0.008, 0.013] | more than we can measure |
| all (about 7.2 hours) | 0.763 | 0.777 | 0.014 [0.011, 0.016] | |

**The rule fixed in advance.** Eight comparisons were the main ones: linear and network, at 10, 30, 60 and 120 minutes. In all eight the other people help (p 0.0016 after the correction for eight tests), and the gain is positive in six people out of six. By the same rule, the gain of the linear model at 120 minutes is called "small".

**The network gives almost the same result as the linear model** when it starts from the others: 0.697 against 0.690 with 10 minutes. From zero it is much worse (0.520 with 10 minutes and 0.637 with 120), because it needs more data. So the simple model is enough here.

**Without any data of the new person** the models are already above chance: 0.626 [0.598, 0.655] for the linear one and 0.650 [0.612, 0.687] for the network.

A mean rank of 0.69 is still far from a reliable recognition. With 10 minutes and the other people, the right video is among the first five of 200 in 8.3 % of the cases. It is 4.1 % from zero, and chance is 2.5 %.

![Where the gain comes from](figures/cross_person_sources.png)

*Left: gain of the linear model for each of the six people (dots) and their mean (line), with the complete EEG (blue) and after removing what the eyes predict (grey). Right: linear model with 10 minutes, mean rank with 95 % interval. From top to bottom: own data and other people; other people, with the own minutes used only for the scale of the signal; other people without own data; own data only; own data and other people with mixed descriptions; all the pairs mixed; only the EEG before the video starts.*

**What the first minutes bring** (exploratory, added after seeing a first result). If we use the 10 minutes only to measure the scale of each channel and how the channels go together, and not to learn anything about videos, we already get 0.672 of the 0.690. So at the beginning a large part of the work is to adapt to the new head, and this does not need to know which video was shown.

**Other questions** (secondary, for the linear model, without a verdict):

- **More people help.** With 10 minutes, the score goes from 0.619 with one other person to 0.692 with five.
- **The others do not need to have seen the same videos.** With 30 minutes, 0.697 on new videos and 0.695 on shared ones.
- **On other days** all the scores are lower, but the gain stays about the same: with 10 minutes, 0.092 on other days and 0.093 on the same days.
- **With a single viewing** in the test, 10 minutes with the others give 0.608 and from zero 0.538.

**The second dataset, PAIR.** There we could test only categories, such as "is there a person?", on clips that the model had never seen. The area under the ROC curve (chance 0.5) goes from 0.534 to 0.575 when the other 19 people are added to 200 trials of the new person, in 20 people out of 20. So the direction is the same in another laboratory, but both the new person and the others come from that laboratory. When we added the people of PAIR to help on EEG Moments, nothing changed (between -0.001 and +0.002). This is a warning: people recorded with another cap and other films may not help.

## Controls

- **Leaks.** When the EEG and the descriptions of the test videos are replaced by noise, the trained models stay identical in every bit. So nothing about the test videos reaches the training.
- **Mixed pairs** give 0.491 to 0.501 for the linear models and 0.498 to 0.507 for the networks. The EEG before the start of the video gives 0.494 to 0.500 and 0.499 to 0.502.
- **Wrong lessons.** If the others learn from mixed descriptions, their help disappears: with 10 minutes the linear model falls to 0.543, below the 0.576 of the own data alone. So the gain comes from what the others teach about the videos.
- **Eyes.** The eyes of different people move in a similar way on the same kind of video, and gaze and pupil alone, learned from the others, give 0.586 without any data of the new person. So we removed from the EEG what the eyes predict. All the scores become lower by about 0.02 to 0.03, but the gain of the linear model stays the same (0.114, 0.069, 0.038 and 0.022 at the four main amounts). For the network a part of the gain disappears (with 10 minutes, from 0.178 to 0.120, on two of the five groups of videos).
- The linear models were written a second time in another program, and the ranks are the same, video by video. The main numbers were also computed again with separate code.

## What this does not show

- **It does not show that the gain survives a change of device, laboratory or films.** Here everything was the same for all six people. The only test that crosses two datasets did not help.
- Six people are few. Each of them is also in the training of the other five, so the six results are not fully independent and the intervals are only approximate.
- It does not show that the model reads the meaning of the video ([page 6](06-meaning-or-simple-features.md)).
- The minutes are minutes of good trials. A real session is longer.
- It says nothing about imagination, sleep and dreams.

## Mistakes and corrections

- The first run of the leak control failed: two identical runs gave slightly different numbers. The cause was the graphics processor, which adds numbers in a random order. We forced a fixed order, and the control passed.
- In the first row of the choice of settings, the network from zero did best with the longest training that we had allowed. So a longer one could have been better still, and leaving it out would have favoured the other people. We added it before seeing any score of a new person. It was not better in the rows that we looked at.
- To save time, the controls of the network use two of the five groups of videos and one random draw, and its main results use two draws instead of three. All the changes are in the protocol, with the time.

## Code and rerun

- Protocol: [`notes/cross_person_protocol_2026-12-29.md`](../notes/cross_person_protocol_2026-12-29.md). A few words about unpublished plans have been removed, and each place is marked.
- Code: [`cross_person/`](../cross_person). Results: [`cross_person/results/summary.json`](../cross_person/results/summary.json) for EEG Moments, [`summary_pair.json`](../cross_person/results/summary_pair.json) for PAIR and [`extras.json`](../cross_person/results/extras.json) for the first five of 200. In these files the letters are: `a` network from zero, `b` network with the others, `c` linear from zero, `d` linear with the others.
- The files prepared on [page 5](05-eeg-moments-recognising-the-video.md) and [page 7](07-slow-part-replication.md) are needed, and those of [page 9](09-pair-viewing-to-imagery.md) for PAIR.
- Order: `check_linear.py`, `dev_linear.py OUT_FILE`, `final_linear.py JOB...`, `check_nets.py`, `dev_nets.py OUT_FILE`, `final_nets.py JOB...`, `pair_embed.py`, `pair_cross.py broken` and `pair_cross.py true`, `pair_to_emd.py dev` and `pair_to_emd.py final`, `summarise.py RUN_DIR`, `summarise_pair.py RUN_DIR`, `verify.py RUN_DIR models` and `verify.py RUN_DIR numbers`, `extras.py RUN_DIR`, and `figures_en.py RESULTS_DIR FIGURE_DIR` for the two figures. The names of the jobs are in the code.
- The networks took about ten hours on our machine. The linear models are much faster.
