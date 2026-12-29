# CineSync test

The experiment is explained in [`docs/04-cinesync-does-it-use-the-eeg.md`](../docs/04-cinesync-does-it-use-the-eeg.md), and the protocol is in [`PROTOCOL.md`](PROTOCOL.md).

## Code by other people

The scripts import the code of the authors of CineSync, which must be in `cinesync/upstream/`. It is not included here, because it is not ours and because its repository does not state a licence (checked on 29 December 2026). Download the version that we used:

```
cd cinesync
git clone https://github.com/yanweifu-sii/CineBrain.git upstream
git -C upstream checkout f8b8ab2f210d30caacaab6c77518a52ffa6977a9
```

We did not change any file of that repository, so there is no patch to apply. The few changes that we needed are made while the program runs, and they are listed at the top of [`scripts/cs_model.py`](scripts/cs_model.py).

## Weights

- `Fudan-fMRI/CineSync` on Hugging Face: `subject-05/1` and `subject-01/1`, file `mp_rank_00_model_states.pt`, plus `latest`.
- `zai-org/CogVideoX-5b` on Hugging Face: `vae/diffusion_pytorch_model.safetensors`.

The paths in the scripts point to our server and must be changed.
