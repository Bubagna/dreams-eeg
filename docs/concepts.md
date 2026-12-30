# Concepts that come back in every experiment

Each idea is explained in a few sentences, with a small example. The examples use invented numbers unless they say otherwise.

## EEG

EEG (electroencephalography) measures small voltages on the scalp with electrodes. The voltages come from many brain cells that are active together. They are tiny, usually some tens of microvolts (millionths of a volt), and they are mixed with signals from blinks, muscles, the heart and electrical equipment. EEG follows the brain from one millisecond to the next, but it says little about where in the brain the activity is.

fMRI (functional magnetic resonance imaging) is the opposite. It gives a detailed picture of where the blood flow changes, but the change is slow and arrives several seconds after the event.

![EEG and fMRI after the same event](figures/eeg_vs_fmri.png)

*Simulated signals, not real data. The top row is what the person sees, the middle row is the EEG and the bottom row is the fMRI. The horizontal axis is time in seconds. The EEG answers after 0.1 to 0.2 seconds, while the fMRI reaches its maximum after about 5 seconds. The labels in the figure are in Italian.*

**Names of the electrodes.** The letters give the place on the head: O is occipital (the back of the head, over the visual areas), P is parietal, T is temporal, C is central and F is frontal. Odd numbers are on the left, even numbers are on the right, and "z" is the middle line. "Oz" is therefore at the back, in the middle.

**Reference.** A voltage is always a difference between two points, so every electrode is measured against a reference electrode. The choice of the reference changes all the numbers.

## Embedding

An embedding is a list of numbers that stands for a picture or a text. It is computed by a network that has already been trained, so that things with a similar meaning get similar lists. For example, "a dog runs on the beach" and "a puppy plays in the sand" get lists that are close to each other, while "a man fixes a car" is far away. We use a public model called SigLIP 2, which gives 1152 numbers for each picture or sentence.

We do not try to draw the video from the EEG. We predict its embedding, and then we look for the video whose embedding is closest to the prediction. This is called retrieval.

## Ridge regression

A linear model computes every output as a weighted sum of the inputs. Here the inputs are the voltages at every electrode and moment, and the outputs are the numbers of the embedding. There are more inputs than examples, so an ordinary linear model would learn the noise by heart. Ridge regression adds a penalty on large weights, and this keeps the model simple. The strength of the penalty is called alpha, and it is chosen on data that are not used for the test.

## Encoder and contrastive training

Our encoder is a small neural network that turns a piece of EEG into an embedding. It is trained with a contrastive rule: the EEG of clip A must be closer to the embedding of clip A than to the embeddings of the other clips.

![Example of a contrastive similarity matrix](figures/contrastive_matrix.png)

*Invented numbers. Every row is a piece of EEG, every column is a video clip, and each cell says how similar the two embeddings are. Training makes the cells on the diagonal (the right pairs) large and the other cells small.*

## Mean rank, and what chance is

For every test trial we order all the candidate videos from the most similar to the least similar to the prediction. Then we ask how many wrong candidates the right video beats. If it beats all of them the rank is 1, if it beats half of them the rank is 0.5, and if it is last the rank is 0. The **mean rank** is the average over all the test trials.

A model that guesses gets 0.5 on average, for any number of candidates, and this is what "chance" means in these pages. Example: with 101 candidates, a right video in position 21 beats 80 wrong videos out of 100, so its rank is 0.80.

A mean rank of 0.58 is a small effect. It means that the right video is on average a little above the middle of the list, and not that 58 % of the answers are right.

"Top-5" is the share of trials in which the right video is among the first five. Its chance level depends on the number of candidates: with 102 candidates it is 5/102, about 4.9 %.

## Area under the ROC curve

This number, also called AUC, is used for questions with a yes or no answer, such as "is there an animal in the video?". Take one video with an animal and one without. The AUC is the probability that the model gives the higher score to the one with the animal. Chance is 0.5 again.

## 95 % interval

A result measured on 102 videos would change a little with other videos. To see how much, we draw many new sets of videos from the ones we have, with repetition, and compute the result every time. This is called a bootstrap. The 95 % interval contains the middle 95 % of these results. In these pages it is written in square brackets, for example 0.580 [0.572, 0.588].

The interval covers only what was drawn again. If we draw videos again but the people are always the same six, the interval says nothing about new people.

## Permutation test and p value

To know if a result could come from luck, we break the link between EEG and videos on purpose. We mix the labels, repeat the analysis, and do this for instance 1000 times. This shows what luck alone gives. The p value is the share of these mixed results that are at least as good as the real one. If 3 mixed results out of 1000 are at least as good, p is about 0.004.

A large p value does not show that there is no effect. It can also mean that the experiment was too small to see it. For this reason we also give, when we have it, the smallest effect that we would have seen 80 % of the time.

Data that follow each other in time need care. Two neighbouring clips of a film look alike and their EEG is alike too, so mixing the clips freely would break more than the link we want to test. In those cases we shift the whole series in time (a circular shift) or we mix only near neighbours.

## Correction for multiple comparisons

With 20 tests at the level p < 0.05, about one will look good by luck even if nothing is there. The Holm correction makes the p values stricter according to how many tests were done together. Where it was used, we say so.

## Cross-validation

We want to test on videos that the model has never seen, but we also want to use all of them. So we divide the 1000 videos in five groups. We train on four groups, test on the fifth, and repeat until each group has been the test once. All the repetitions of a video stay in the same group.

## Information leakage

There is a leak when something about the test data reaches the training, or when the model can find the right answer by a road that has nothing to do with the question. Some examples from this project:

- If the repetitions of one video are both in the training and in the test, the model can recognise the video without generalising.
- In a TV episode, the moment in the episode already says something about the scene. A guess from the position alone, without any EEG, gives a mean rank of 0.576 in our test on CineBrain.
- If all the clips are always shown in the same order, a slow drift of the EEG looks like recognition of the clip.
- A filter can carry a little of the response to the start of the video into later moments.

We look for leaks with controls that must give chance: mixed pairs, EEG recorded before the video starts, the EEG of the previous trial, and the position alone.

## The same clock for the brain and for the stimulus

A model learns from pairs: this piece of EEG goes with this picture. If the pairs are wrong, the result is at chance, and it looks exactly like "the EEG does not contain the information". So the times must be checked before the training, and **every kind of stimulus must be checked on its own**. In CineBrain the sound follows the EEG, while each video clip starts 3.96 seconds after the one before and not 4. The difference is less than 0.04 seconds for each clip, but it adds up to about 10 seconds in an episode. We had checked only the sound, and two of our experiments were lost for this reason (see [page 1](01-cinebrain-data-check.md)).

## Measures fixed in advance, and exploratory measures

When you try twenty analyses and report the best one, the best one is partly luck. For this reason, before most of the experiments we wrote a protocol with the main measure, the controls and the rule for the verdict. The protocols are in [`notes/`](../notes), and later changes are written at their end with the date and the reason. An analysis that was decided after seeing results is called **exploratory** in these pages. It can suggest an idea, but only new data can confirm it.

## Positive control

A positive control is a test that must succeed if the method works at all. If it fails, a negative result cannot be interpreted. For example, before saying that a model ignores the EEG in the generated videos, we must show that the same method sees the effect of a signal that the model certainly uses.
