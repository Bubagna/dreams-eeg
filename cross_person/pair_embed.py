"""SigLIP 2 text vectors of the 20 PAIR class names (order from the authors' archived_code/benchmark/Config.py), same model and pooling as eeg_moments/targets.py."""
import numpy as np
import torch
from pathlib import Path
from transformers import AutoModel, AutoProcessor

NAME, REV = "google/siglip2-so400m-patch14-384", "e8e487298228002f3d8a82e0cd5c8ea9c567f57f"
CLASSES = ["animals", "plants", "water", "mountains", "weather", "a person smiling", "a person running", "a person reading", "people having a conversation", "a person eating",
           "electronics", "furniture", "vehicles", "clothing", "recreational items", "a meeting", "a festival", "a sports competition", "a parade", "a disaster"]
FORMS = ["{}", "a video of {}", "a scene with {}"]
proc = AutoProcessor.from_pretrained(NAME, revision=REV, local_files_only=True)
model = AutoModel.from_pretrained(NAME, revision=REV, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).cuda().eval()
tok = proc.tokenizer([f.format(c) for c in CLASSES for f in FORMS], padding="max_length", truncation=True, max_length=64, return_tensors="pt")
with torch.inference_mode():
    y = model.get_text_features(input_ids=tok["input_ids"].cuda())
y = (y if torch.is_tensor(y) else y.pooler_output).float().cpu().numpy()
y /= np.linalg.norm(y, axis=1, keepdims=True)
y = y.reshape(20, len(FORMS), -1).mean(1)
np.save(Path.home() / "dreams/runs/cross_person/pair_class_text.npy", y / np.linalg.norm(y, axis=1, keepdims=True))
print(y.shape)
