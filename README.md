# DREAMS: decoding visual content from EEG

DREAMS (Decoding Representations of Experience Across Mental States) is a student project at EPFL. Its long-term question is whether the visual content of a dream can be read from EEG, which records small voltages on the scalp. **We are far from that.** This repository contains the first steps, made with public recordings of people who are awake: they watch videos, and in one case they imagine them.

> **Correction, 30 December 2026.** The two negative results that we had published on the CineBrain dataset (experiments 2 and 3) are not valid. We had paired the EEG with the wrong pictures for most of every episode. It was our mistake: we had checked the times only with the sound, and in this dataset the pictures follow a slightly different clock. The [first page](docs/01-cinebrain-data-check.md) explains the error and how to correct it. On 1 January 2027 we finished repeating both with the right times ([page 11](docs/11-cinebrain-right-clock.md)): the cuts of the film can be read in the EEG, and recognising the clip is still undecided, with a score very close to chance.

Every experiment has a page that explains it from the beginning, including what failed. If you do not know EEG or statistics, start with [the concepts](docs/concepts.md).

## The idea in short

Nobody can record a dream together with its true video. So a model has to be trained while people watch videos, and then used when the pictures come from inside. This gives three steps: watching, imagining, and dreaming. Our work so far is almost all on the first step, with one test on the second.

In all the experiments we do the same kind of test. The model receives a piece of EEG and orders a list of candidate videos, and we look at the position of the right one. The result is a **mean rank**: 0.5 is what a guess gives, and 1 means that the right video is always first.

## Results so far

| # | Experiment | Question | Answer | Main number (chance) | Main limit |
|---|---|---|---|---|---|
| 1 | [Check of the CineBrain files](docs/01-cinebrain-data-check.md) | Do the EEG and the videos match in time? | Not as they are: **the pictures fall behind the EEG**, by about 10 s at the end of an episode, and in most of Season 7 the EEG seems to be late. The pictures can be corrected, and so can the EEG of five of those ten episodes | About 3.9 of 5.4 training hours usable | The EEG was tested against the sound, and for the pictures the match is deduced. Corrected files checked in one person |
| 2 | [EEG encoder on CineBrain](docs/02-cinebrain-encoder.md) | Can we find the clip of a TV series from the EEG? | **Not known: our pairs of EEG and picture were wrong** | 0.507 (0.5), two people, not valid as evidence | Our mistake; repeated with the right times in experiment 11 |
| 3 | [Cuts of the film](docs/03-cinebrain-shot-cuts.md) | Does the EEG answer to the cuts? | **Not known: our times of the cuts were wrong** | p 0.61; correlation 0.013 (0), not valid as evidence | The same mistake, and an error in our code; repeated in experiment 11 |
| 4 | [CineSync](docs/04-cinesync-does-it-use-the-eeg.md) | Does the released model with fMRI and EEG use the EEG? | Practically not, in the released files | Output changes by 0.0004 % without the right EEG, by 30 % without the right fMRI | **The positive control on the videos failed**; nothing can be said about the EEG-only version |
| 5 | [EEG Moments](docs/05-eeg-moments-recognising-the-video.md) | Can we recognise short separate videos never seen before? | **Yes** | 0.864 (0.5), two people, 24 viewings | 0.66 with one viewing; it may use simple features |
| 6 | [Meaning or simple features](docs/06-meaning-or-simple-features.md) | Is it motion? Is anything left after the first second? | Motion: **almost not tested**. Afterwards: **main measures negative** | 0.508 and 0.482 (0.5) | The videos are needed to measure simple features |
| 7 | [Slow part, new people](docs/07-slow-part-replication.md) | Does a small late effect repeat in four new people? | **Yes**, small | 0.580 (0.5) | It may be only the end of the first response |
| 8 | [Number of electrodes](docs/08-number-of-electrodes.md) | How many electrodes are needed? | 16 at the back of the head are close to 127 | 0.728 against 0.734 (0.5), six people | The data were cleaned with all the electrodes; the comparison is exploratory |
| 9 | [PAIR, from watching to imagining](docs/09-pair-viewing-to-imagery.md) | Does a model trained on watching work on imagining? | **A passage is seen, but it cannot be told apart from a trace of the video** | 0.509 (0.5), 20 people | Just above chance |
| 10 | [A model that starts from other people](docs/10-model-trained-on-other-people.md) | Does a model trained on other people save recording time for a new person? | **Yes**, mostly in the first hour | 10 minutes are worth about 55 from zero; 0.690 against 0.576 (0.5), six people | Same cap, laboratory and films for everybody, so this is closer to a maximum |
| 11 | [CineBrain with the right clock](docs/11-cinebrain-right-clock.md) | With the right times, can we find the clip, and does the EEG answer to the cuts? | Clip: **undecided**, and in any case very small. Cuts: **yes** | Clip 0.513 (0.5), p 0.087 after the correction; cuts p 0.0001. Three people, training episodes only | The response to the cuts may come from the eyes; our first test of chance was too generous and we corrected it after seeing the result |

![Main results on EEG Moments](docs/figures/eeg_moments_result.png)

*Horizontal axis: mean rank of the right video, where 0.5 is chance and 1 means always first. Blue is subject 1 and orange is subject 2. All the rows are EEG Moments (experiment 5): the linear model and the repaired encoder succeed, and the first encoder does not. An earlier version of this figure also had the results on CineBrain, which we removed because they are not valid. The words in the older figures are in Italian, and the caption of each figure explains them.*

## What we have learned

- **With short videos that start suddenly and are repeated, a simple linear model works well.** It is as good as our network. With a continuous film, recorded inside an MRI scanner, the same two models are at chance or very close to it. Many things differ between the two datasets, so we cannot say which one is the reason.
- **What we decode is mostly the response to the appearance of the video.** After the first second a small slow signal is left. This is a problem for dreams, where nothing appears on a screen.
- **The times must be checked for each kind of stimulus.** In the first dataset we checked the sound and took the pictures for granted. The sound was right and the pictures were not, and we had to repeat two experiments for this reason.
- **Other people help.** A model that starts from other people needs much less recording time from a new one, at least with the same device and the same films.
- **Simple tricks can look like decoding.** In a TV episode, knowing only the position in the episode and no EEG gives a mean rank of 0.576.
- **A test needs its own test.** In the experiment on imagination, a control seemed to exclude a passive trace of the video. An artificial example showed that the control could not see such a trace. In the last experiment on CineBrain, a run without any signal showed that our test of chance was too generous.

## What is still open

- Does the model use the meaning of the video, or its brightness, colours, motion and sound?
- Is the slow signal after the first second a signal of its own, or the end of the first response?
- Can imagination be separated from a trace of the video just seen? This needs a new experiment, for example with two clips and a signal that tells which one to imagine.
- Is the score of 0.513 on CineBrain a real effect? More people or more hours would be needed to know, and it would be too small to be useful.
- Why is the EEG of most episodes of Season 7 late in CineBrain?
- How much do other people help when the device, the laboratory and the films are different?
- Nothing here has been tested on sleep.

Other tests are in progress. They are not in this repository yet.

## How we work

Before most experiments we wrote a protocol with the main measure, the controls and the rule for the verdict. The protocols are in [`notes/`](notes), and changes are added at the end with the date and the reason. An analysis that was decided after seeing results is called exploratory. When an experiment fails, or when a control fails, the page says so in the first lines. When we find a mistake after the publication, we correct the page, keep the old numbers and say what changed.

Most of the code was written with the help of Claude, an AI model by Anthropic.

## Folders

| Folder | Content |
|---|---|
| [`docs/`](docs) | One page for each experiment, the [concepts](docs/concepts.md) and the figures |
| [`notes/`](notes) | Protocols, with their changes |
| [`scripts/`](scripts), [`jobs/`](jobs), [`configs/`](configs) | Experiments 1, 2 and 3 on CineBrain: programs, job files for the server, settings |
| [`cinebrain_v2/`](cinebrain_v2) | Experiment 1, check of the corrected files and of the clock of the pictures |
| [`cinebrain_clock/`](cinebrain_clock) | Experiment 11, CineBrain with the right clock |
| [`cinesync/`](cinesync) | Experiment 4 |
| [`eeg_moments/`](eeg_moments) | Experiment 5, and in its subfolders [`semantic/`](eeg_moments/semantic) (6), [`slow_replication/`](eeg_moments/slow_replication) (7) and [`electrodes/`](eeg_moments/electrodes) (8) |
| [`pair/`](pair) | Experiment 9 |
| [`cross_person/`](cross_person) | Experiment 10 |

The small result files of experiments 5 to 11, and of the check of the corrected CineBrain files, are in the `results/` folder of each one. **The other results of experiments 1 to 4 are only on our server**, so for now those numbers cannot be checked from this repository.

## How to run it again

The programs were written for one machine: an NVIDIA DGX Spark, with an ARM processor, one GPU and 128 GB of shared memory, which runs jobs with Slurm. Before running them elsewhere you must change the paths, because they are written in the code:

- the root of the project is `~/dreams`,
- the data are in `/srv/projects/DREAMS/data`,
- the `.sbatch` files have their own path for the logs.

We used Python 3.12 with these versions: numpy 2.5.5, scipy 1.18.1, pandas 3.1.2, torch 2.14.1, transformers 5.27.1, mne 1.13.2, mffpy 0.11.0, h5py 3.16.0, av 19.1.0, pillow 13.0.0, matplotlib 3.11.2 and huggingface_hub 2.8.0. The scores of experiment 4 also need scikit-image. There is no installation file yet.

The linear models of experiments 5 to 9 run on the processor. The encoders need a GPU, and we ran the linear models of experiment 10 on a GPU too. CineSync needs about 49 GB of GPU memory. Each page lists the programs in the right order. The easiest experiment to repeat is number 9, because the data are small (about 8 GB) and the download program checks them.

## Data, models and licences

**No recordings, no videos and no model weights are in this repository.** Download them from their sources and respect their terms. We read the licences on the pages of the sources on 29 December 2026.

| Source | Used in | Licence |
|---|---|---|
| [CineBrain](https://huggingface.co/datasets/Fudan-fMRI/CineBrain) (Gao et al., arXiv 2503.06940), version `bb3afbd08c` for all of them, and the corrected version `9e2aa0fdf6` for the new check of experiment 1 | 1 to 4 | Apache-2.0 |
| [CineSync weights](https://huggingface.co/Fudan-fMRI/CineSync) | 4 | None stated |
| [CineSync code](https://github.com/yanweifu-sii/CineBrain) | 4 | None stated, so it is not copied here; see [`cinesync/README.md`](cinesync/README.md) |
| [CogVideoX-5b](https://huggingface.co/zai-org/CogVideoX-5b) (video decoder) | 4 | Its own licence, to be read on its page |
| [EEG Moments](https://openneuro.org/datasets/ds008257) (Gifford et al. 2026, doi 10.1038/s41597-026-08751-6) | 5 to 8, 10 | CC0 |
| Videos of EEG Moments | Not used | Must be downloaded separately, under their own conditions |
| [PAIR](https://huggingface.co/datasets/skywalker-p/PAIR) (Fang et al., arXiv 2610.13120), version 1.0.0 | 9, 10 | CC BY-NC 4.0 (non-commercial use, with attribution) |
| [SigLIP 2](https://huggingface.co/google/siglip2-so400m-patch14-384) (embeddings) | 2, 4 to 8, 10 | Apache-2.0 |
| [all-mpnet-base-v2](https://huggingface.co/sentence-transformers/all-mpnet-base-v2) (secondary target) | 5, 6 | Apache-2.0 |

**The licence of this repository is still to be decided.** Until then there is no permission to reuse the code or the text. The results in `pair/results/` and in `cross_person/results/summary_pair.json` come from data with a non-commercial licence.
