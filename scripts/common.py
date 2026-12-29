from pathlib import Path

RAW = Path("/srv/projects/DREAMS/data/CineBrain")
CLIPS = Path("/srv/projects/DREAMS/data/extracted/CineBrain/clips")
OUT = Path("/srv/projects/DREAMS/data/processed/cinebrain_sub01")
SCRATCH = Path.home() / "dreams/scratch"

N_EP, CLIPS_PER_EP, SEG_PER_CLIP = 20, 270, 5
SEG_PER_EP = CLIPS_PER_EP * SEG_PER_CLIP
N_CLIPS = N_EP * CLIPS_PER_EP
N_TRAIN_EP = 18
N_EEG, SEG_LEN, FS_RAW, FS = 64, 800, 1000, 200
CLIP_LEN = 4 * FS
EPISODES = [f"S07E{i:02d}" for i in range(1, 11)] + [f"S09E{i:02d}" for i in range(1, 11)]
