"""Load the released CineSync model on the Spark with the authors' code. The upstream files are not edited: every change is a runtime patch listed here.

1. SigLIP path: the authors' absolute path is redirected to the local copy of the same model (not used at inference).
2. torch.load: weights_only=True with a short allow list (numpy arrays of the RNG state), memory mapped.
3. VAE ckpt_path set to null, because the checkpoint already holds the VAE.
"""
import argparse, os, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path.home() / "dreams/cinesync"
WEIGHTS = Path("/srv/projects/DREAMS/data/CineSync")
SIGLIP = next((Path.home() / ".cache/huggingface/hub/models--google--siglip2-so400m-patch14-384/snapshots").glob("*"))
sys.path.insert(0, str(ROOT / "upstream"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")


def load(sub):
    os.chdir(ROOT / "upstream")
    import transformers
    orig_fp = transformers.AutoModel.from_pretrained
    transformers.AutoModel.from_pretrained = lambda p, *a, **k: orig_fp(str(SIGLIP) if "siglip2-so400m-patch14-384" in str(p) else p, *a, **k)
    torch.serialization.add_safe_globals([np._core.multiarray._reconstruct, np.ndarray, np.dtype, type(np.dtype(np.uint32)), set])
    orig_load = torch.load
    torch.load = lambda f, *a, **k: orig_load(f, *a, **{**k, "weights_only": True, "mmap": True})
    from arguments import get_args
    from diffusion_video_brain import SATVideoDiffusionEngineBrain
    from sat.model.base_model import get_model
    from sat.training.model_io import load_checkpoint

    d = WEIGHTS / f"subject-{sub}"
    (d / "latest").write_text("1")
    args = get_args(["--base", "configs/cogvideox_5b_lora_brain_va.yaml", f"configs/infer_brain_va_5b_sub{sub}.yaml", str(ROOT / "configs/spark_overrides.yaml"), "--seed", "42"])
    args = argparse.Namespace(**vars(args))
    del args.deepspeed_config
    args.load = str(d)
    args.model_config.first_stage_config.params.cp_size = 1
    args.model_config.network_config.params.transformer_args.model_parallel_size = 1
    args.model_config.network_config.params.transformer_args.checkpoint_activations = False
    args.model_config.loss_fn_config.params.sigma_sampler_config.params.uniform_sampling = False
    t = time.time(); model = get_model(args, SATVideoDiffusionEngineBrain); print("built", time.time() - t, flush=True)
    # strict comparison of names, shapes and values, independent of the authors' permissive loader
    sd = torch.load(d / "1/mp_rank_00_model_states.pt", map_location="cpu")["module"]
    own = model.state_dict()
    print("missing keys", sorted(set(own) - set(sd))); print("unexpected keys", sorted(set(sd) - set(own)))
    load_checkpoint(model, args); own = model.state_dict()
    bad = [k for k in sd if k in own and not torch.equal(own[k].cpu(), sd[k].to(own[k].dtype))]
    print("tensors", len(sd), "different after loading", bad[:10], len(bad), "dtypes", {str(v.dtype) for v in own.values()}, flush=True)
    model.eval(); torch.load = orig_load
    return model, args


@torch.no_grad()
def condition(model, fmri, eeg):
    """fmri (5, 18946), eeg (5, 64, 800) -> the same call as sample_brain_va.py"""
    b = {"fmri": torch.from_numpy(np.asarray(fmri))[None].cuda(), "eeg": torch.from_numpy(np.asarray(eeg))[None].cuda(), "num_frames": 33}
    return model.conditioner.get_unconditional_conditioning(b, force_uc_zero_embeddings=["fmri"])


@torch.no_grad()
def generate(model, c, uc, seed):
    """Same seed -> same initial noise and same noise at every step."""
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    z = model.sample(c, uc=uc, batch_size=1, shape=(9, 16, 60, 90)).to("cuda").permute(0, 2, 1, 3, 4).contiguous()
    x = model.decode_first_stage(z).to(torch.float32).permute(0, 2, 1, 3, 4).contiguous()
    x = torch.clamp((x + 1) / 2, 0, 1).cpu()[0]
    return (255.0 * x).numpy().astype(np.uint8).transpose(0, 2, 3, 1), z.float().cpu().numpy()
