# 4. Does the released CineSync model use the EEG?

*22 and 23 December 2026; corrected on 30 December 2026*

**In short.** CineSync is a published model that generates video from fMRI and EEG together. In the released files, the EEG has practically no effect: when we replace it with the EEG of another clip, the signal that guides the video changes by 0.0004 %, as much as when we replace it with zeros. The test on the generated videos cannot be interpreted, because its positive control failed. **This page is about the released files only. Nothing here can be concluded about the version with EEG alone that the paper describes, because its weights are not published.**

> We used the CineBrain files of 22 December 2026, before the correction of 23 December (see [page 1](01-cinebrain-data-check.md)). The model weights are those published in December 2025.
>
> **The clock of the pictures.** On 30 December we found that in CineBrain the pictures fall behind the brain signals, by up to about 10 seconds at the end of an episode, when they are paired as the description of the dataset says. We had paired them in that way. The main conclusion does not depend on this: we change the EEG and look at how much the output changes, and no picture enters this test. The scores that compare something with the true clip do depend on it, and they are marked below.

## The question

The authors (Gao et al., [arXiv 2503.06940](https://arxiv.org/abs/2503.06940)) publish a model that receives fMRI and EEG and reconstructs the clip that the person was watching. How much of the result comes from the EEG?

## Why it matters

EEG is cheap and can be used during sleep, while fMRI cannot be used at home. If a model works with EEG, it is a possible starting point for us. If its result comes from the fMRI only, it is not.

![How CineSync works](figures/cinesync_diagram.png)

*Our own drawing. The fMRI and the EEG each enter an encoder. The two results are joined in one signal, which guides a video generator (CogVideoX-5B). We call the part before the generator the "conditioner".*

## The data

The released model with fMRI and EEG for subject 5, and the 540 test clips (episodes S11E09 and S11E10). For the conditioner we repeated the check with the model and the EEG of subject 1, whose EEG is in the right order.

## The method

We change one input at a time and look at what happens.

Here "right clip" means the brain signals that the description of the dataset gives to the clip with the same number.

| Condition | fMRI | EEG |
|---|---|---|
| A | right clip | right clip |
| B | right clip | another clip |
| C | another clip | right clip |
| D | another clip | another clip |

1. **Conditioner.** For all 540 clips we compute the guiding signal and measure how much it changes, as a percentage of its size.
2. **Videos.** We generated 56 videos for 24 clips (414 seconds of computation for each video). Then we measured whether the generated video is closer to the true clip than to the other 539.

The positive control for the videos was the comparison between A and C. The fMRI certainly enters the model, so changing it must make the right clip harder to find. We had decided before that, if this control fails, the videos say nothing about the EEG.

## The results

**Conditioner.**

| Change of the guiding signal | Subject 5 | Subject 1 |
|---|---|---|
| fMRI of another clip | 30.4 % | 18.3 % |
| EEG of another clip | 0.0004 % | 0.0005 % |
| EEG replaced with zeros | 0.0003 % | 0.0003 % |

So the released model, with the released files, ignores the EEG almost completely.

A probable cause, which we have not proved, is the unit. The EEG in the files is in volts, so its values are about 0.00001, and the network receives numbers that are nearly zero. If we multiply the EEG by 10,000 the guiding signal changes by 4 %. We also tried to recognise the clip from the guiding signal, with several units, and we got 0.48 to 0.53 (chance 0.5). This score needs the right pairs of EEG and picture, and our pairs were wrong for most of every episode. So it is not evidence, and we cannot say if a larger unit would make the released model work with EEG.

**Videos.** The mean rank of the true clip is 0.579 [0.451, 0.702] with the right fMRI and 0.492 [0.373, 0.612] with the fMRI of another clip. The difference is 0.086 [-0.026, 0.193], p 0.15. **The positive control failed**, so we do not interpret the videos for the EEG. With 24 clips we could have seen only a difference of about 0.16. The wrong clock is one more possible reason for the failure, because the true clip and the fMRI with the same number are up to about 10 seconds apart.

Two measures of picture quality that are used in this field do not separate the right fMRI from the wrong one in our sample: SSIM is 0.329 against 0.313, and PSNR is 12.40 against 12.33. The paper reports 0.296 and 12.17 for subject 5. This comparison also uses the true clip, so it has the same problem with the times.

## Controls

- The same input twice gives exactly the same output.
- We also generated four clips on which the model had been trained. Two were reconstructed almost exactly (same place and same framing), one partly and one not. This is compatible with a model that remembers its training clips, but four clips do not prove it.

## What this does not show

- It says nothing about the EEG-only version of the paper.
- The released EEG of subject 5 is not in the right time order. So for subject 5 the test shows that the output does not depend on the EEG, but not whether the model could use a correct EEG. The check on subject 1 does not have this problem.
- It does not show that the model ignores the fMRI. The videos were too few to decide.
- The authors do not publish the files that say which brain segments go with each clip, so we rebuilt the pairing from the description of the dataset. An error of ours in this step would make the scores worse. We know now that the rule in that description does not keep pictures and brain signals together ([page 1](01-cinebrain-data-check.md)). We do not know which pairs the authors used to train the model.

## Mistakes and corrections

- In the first version of this page we wrote that the clip cannot be recognised from the guiding signal even with a larger EEG, and that a larger unit alone does not make the model work. The pairs behind that score were wrong, so we withdraw the sentence.
- A trial run with true clips instead of generated videos showed that a perfect generator would get about 0.14 in condition C, and not 0.5, because the replacement clips are chosen to be unlike the target. So the difference between A and C is larger than the real ability to recognise the clip. For this reason we added the comparison of A with 0.5 (p 0.23).
- The first plan had 14 clips with all four conditions. We changed it to 24 clips before any test video existed, when we saw that the EEG had almost no effect on the conditioner. The reason is in the protocol.
- Two errors in the code (a wrong column name, and an infinite value for identical videos) were found with the trial run and repaired before the real scores.

## Code and rerun

- Protocol with all the changes: [`cinesync/PROTOCOL.md`](../cinesync/PROTOCOL.md).
- Code: [`cinesync/scripts/`](../cinesync/scripts). `cond_analysis.py` does the test on the conditioner, `gen.py` generates the videos, `evaluate.py` and `stats.py` compute the scores.
- The authors' code is not included here. [`cinesync/README.md`](../cinesync/README.md) says which version to download.
- The weights take about 30 GB for each subject, and one video takes about 7 minutes on our machine with 49 GB of memory.
- The result files and the videos are on our server. We do not publish the generated videos, because they imitate a TV series.
