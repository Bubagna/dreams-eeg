"""Compare first-layer weights of two released checkpoints element by element (remote range reads)."""
import numpy as np
from remote_ckpt import fetch, open_ckpt
U = "https://huggingface.co/Fudan-fMRI/CineSync/resolve/main/subject-{}/1/mp_rank_00_model_states.pt"
A, B = open_ckpt(U.format("01")), open_ckpt(U.format("05"))
P = "conditioner.embedders.0."
for k in ["eeg_encoder.input_proj.weight", "eeg_encoder.input_proj.bias", "eeg_encoder.cls_token", "eeg_encoder.pos_embed", "eeg_encoder.encoder_layers.0.norm1.weight",
          "eeg_encoder.encoder_layers.0.self_attn.q_proj.weight", "eeg_encoder.encoder_layers.11.feed_forward.fc1.weight", "eeg_encoder.out_proj.weight", "eeg_encoder.cls_proj.weight",
          "fmri_encoder.channel_proj.weight", "fmri_encoder.channel_proj.bias", "fmri_encoder.spatial_proj.weight", "fmri_encoder.pos_embed", "fmri_encoder.transformer.layers.0.self_attn.q_proj.weight",
          "fmri_encoder.out_proj.weight", "fmri_encoder.cls_proj.weight", "fmri_eeg_linear.weight", "v_clip_linear.weight"]:
    a, b = (fetch(c[0], c[1], c[2]["module"][P + k]) for c in (A, B))
    print(f"{k:60s} identical {np.mean(a == b):.4f}  rms diff / rms {np.sqrt(np.mean((a-b)**2)/np.mean(a**2)):.4g}", flush=True)
