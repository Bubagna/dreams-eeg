# DREAMS: decoding visual content from EEG

DREAMS (Decoding Representations of Experience Across Mental States) is a student project at EPFL. Its long-term question is whether the visual content of a dream can be read from EEG, which records small voltages on the scalp. **We are far from that.** This repository contains the first steps, made with public recordings of people who are awake: they watch videos, and in one case they imagine them.

Every experiment has a page that explains it from the beginning, including what failed. If you do not know EEG or statistics, start with [the concepts](docs/concepts.md).

## The idea in short

Nobody can record a dream together with its true video. So a model has to be trained while people watch videos, and then used when the pictures come from inside. This gives three steps: watching, imagining, and dreaming. Our work so far is almost all on the first step, with one test on the second.

In all the experiments we do the same kind of test. The model receives a piece of EEG and orders a list of candidate videos, and we look at the position of the right one. The result is a **mean rank**: 0.5 is what a guess gives, and 1 means that the right video is always first.

## Results so far

| # | Experiment | Question | Answer | Main number (chance) | Main limit |
|---|---|---|---|---|---|
| 1 | [Check of the CineBrain files](docs/01-cinebrain-data-check.md) | Do the EEG and the videos match in time? | Only in part, in the version that we used | 2.4 of 5.4 training hours verified | The authors published corrected files on 23 December 2026, which we have not tested |
| 2 | [EEG encoder on CineBrain](docs/02-cinebrain-encoder.md) | Can we find the clip of a TV series from the EEG? | **No** | 0.507 (0.5), two people | Our network had a flaw; a small effect is not excluded |
| 3 | [Cuts of the film](docs/03-cinebrain-shot-cuts.md) | Does the EEG answer to the cuts? | **Main measure negative**; a second one is confirmed but minuscule | p 0.61; correlation 0.013 (0) | Eye movements can explain the small effect |
| 4 | [CineSync](docs/04-cinesync-does-it-use-the-eeg.md) | Does the released model with fMRI and EEG use the EEG? | Practically not, in the released files | Output changes by 0.0004 % without the right EEG, by 30 % without the right fMRI | **The positive control on the videos failed**; nothing can be said about the EEG-only version |
| 5 | [EEG Moments](docs/05-eeg-moments-recognising-the-video.md) | Can we recognise short separate videos never seen before? | **Yes** | 0.864 (0.5), two people, 24 viewings | 0.66 with one viewing; it may use simple features |
| 6 | [Meaning or simple features](docs/06-meaning-or-simple-features.md) | Is it motion? Is anything left after the first second? | Motion: **almost not tested**. Afterwards: **main measures negative** | 0.508 and 0.482 (0.5) | The videos are needed to measure simple features |
| 7 | [Slow part, new people](docs/07-slow-part-replication.md) | Does a small late effect repeat in four new people? | **Yes**, small | 0.580 (0.5) | It may be only the end of the first response |
| 8 | [Number of electrodes](docs/08-number-of-electrodes.md) | How many electrodes are needed? | 16 at the back of the head are close to 127 | 0.728 against 0.734 (0.5), six people | The data were cleaned with all the electrodes; the comparison is exploratory |
| 9 | [PAIR, from watching to imagining](docs/09-pair-viewing-to-imagery.md) | Does a model trained on watching work on imagining? | **A passage is seen, but it cannot be told apart from a trace of the video** | 0.509 (0.5), 20 people | Just above chance |

![Main results on EEG Moments and CineBrain](docs/figures/eeg_moments_result.png)

*Horizontal axis: mean rank of the right video, where 0.5 is chance and 1 means always first. Blue is subject 1 and orange is subject 2. Upper group: EEG Moments (experiment 5), where the linear model and the repaired encoder succeed and the first encoder does not. Lower group: CineBrain (experiment 2). The words in the figures are in Italian, and the caption of each figure explains them.*

## What we have learned

- **The recording matters more than the model.** With short videos that start suddenly and are repeated, a simple linear model works well. With a continuous film seen once inside an MRI scanner, nothing that we tried works.
- **What we decode is mostly the response to the appearance of the video.** After the first second a small slow signal is left. This is a problem for dreams, where nothing appears on a screen.
- **The data must be checked before the training.** In the first dataset, part of the pairs of EEG and video did not match.
- **Simple tricks can look like decoding.** In a TV episode, knowing only the position in the episode and no EEG gives 0.576, more than our models.
- **A test needs its own test.** In the experiment on imagination, a control seemed to exclude a passive trace of the video. An artificial example showed that the control could not see such a trace.

## What is still open

- Does the model use the meaning of the video, or its brightness, colours, motion and sound?
- Is the slow signal after the first second a signal of its own, or the end of the first response?
- Can imagination be separated from a trace of the video just seen? This needs a new experiment, for example with two clips and a signal that tells which one to imagine.
- Do the results on CineBrain change with the corrected files?
- Nothing here has been tested on sleep.

Two pieces of work are in progress. They are not in this repository yet, and they will be added when they are finished: the first asks whether a model trained on other people saves recording time for a new person, and the second simulates how much EEG is needed to see watching carry over to imagining.

## How we work

Before most experiments we wrote a protocol with the main measure, the controls and the rule for the verdict. The protocols are in [`notes/`](notes), and changes are added at the end with the date and the reason. An analysis that was decided after seeing results is called exploratory. When an experiment fails, or when a control fails, the page says so in the first lines.

Most of the code was written with the help of Claude, an AI model by Anthropic.

## Folders

| Folder | Content |
|---|---|
| [`docs/`](docs) | One page for each experiment, the [concepts](docs/concepts.md) and the figures |
| [`notes/`](notes) | Protocols, with their changes |
| [`scripts/`](scripts), [`jobs/`](jobs), [`configs/`](configs) | Experiments 1, 2 and 3 on CineBrain: programs, job files for the server, settings |
| [`cinesync/`](cinesync) | Experiment 4 |
| [`eeg_moments/`](eeg_moments) | Experiment 5, and in its subfolders [`semantic/`](eeg_moments/semantic) (6), [`slow_replication/`](eeg_moments/slow_replication) (7) and [`electrodes/`](eeg_moments/electrodes) (8) |
| [`pair/`](pair) | Experiment 9 |

The small result files of experiments 5 to 9 are in the `results/` folder of each experiment. **The results of experiments 1 to 4 are only on our server**, so for now the numbers on those pages cannot be checked from this repository.

## How to run it again

The programs were written for one machine: an NVIDIA DGX Spark, with an ARM processor, one GPU and 128 GB of shared memory, which runs jobs with Slurm. Before running them elsewhere you must change the paths, because they are written in the code:

- the root of the project is `~/dreams`,
- the data are in `/srv/projects/DREAMS/data`,
- the `.sbatch` files have their own path for the logs.

We used Python 3.12 with these versions: numpy 2.5.5, scipy 1.18.1, pandas 3.1.2, torch 2.14.1, transformers 5.27.1, mne 1.13.2, mffpy 0.11.0, h5py 3.16.0, av 19.1.0, pillow 13.0.0 and matplotlib 3.11.2. The scores of experiment 4 also need scikit-image. There is no installation file yet.

The linear models of experiments 5 to 9 run on the processor. The encoders need a GPU, and CineSync needs about 49 GB of GPU memory. Each page lists the programs in the right order. The easiest experiment to repeat is number 9, because the data are small (about 8 GB) and the download program checks them.

## Data, models and licences

**No recordings, no videos and no model weights are in this repository.** Download them from their sources and respect their terms. We read the licences on the pages of the sources on 29 December 2026.

| Source | Used in | Licence |
|---|---|---|
| [CineBrain](https://huggingface.co/datasets/Fudan-fMRI/CineBrain) (Gao et al., arXiv 2503.06940), version `bb3afbd08c` | 1 to 4 | Apache-2.0 |
| [CineSync weights](https://huggingface.co/Fudan-fMRI/CineSync) | 4 | None stated |
| [CineSync code](https://github.com/yanweifu-sii/CineBrain) | 4 | None stated, so it is not copied here; see [`cinesync/README.md`](cinesync/README.md) |
| [CogVideoX-5b](https://huggingface.co/zai-org/CogVideoX-5b) (video decoder) | 4 | Its own licence, to be read on its page |
| [EEG Moments](https://openneuro.org/datasets/ds008257) (Gifford et al. 2026, doi 10.1038/s41597-026-08751-6) | 5 to 8 | CC0 |
| Videos of EEG Moments | Not used | Must be downloaded separately, under their own conditions |
| [PAIR](https://huggingface.co/datasets/skywalker-p/PAIR) (Fang et al., arXiv 2610.13120), version 1.0.0 | 9 | CC BY-NC 4.0 (non-commercial use, with attribution) |
| [SigLIP 2](https://huggingface.co/google/siglip2-so400m-patch14-384) (embeddings) | 2, 4 to 8 | Apache-2.0 |
| [all-mpnet-base-v2](https://huggingface.co/sentence-transformers/all-mpnet-base-v2) (secondary target) | 5, 6 | Apache-2.0 |

**The licence of this repository is still to be decided.** Until then there is no permission to reuse the code or the text. The results in `pair/results/` come from data with a non-commercial licence.
