from pathlib import Path

REPO = "Fudan-fMRI/CineBrain"
REV = "9e2aa0fdf6417bcab48f546c33808a8f9757d4da"
DATA = Path("/srv/projects/DREAMS/data/CineBrain_v2")
OLD = Path.home() / "dreams/scratch"
RUNS = Path.home() / "dreams/runs/cinebrain_v2"
EPISODES = [f"S{s:02d}E{i:02d}" for s in (7, 9, 11) for i in range(1, 11)]
FS, T = 50, 54000
