"""Contact sheet: true clip above generated clip. Usage: sheet.py out.png true.mp4 gen.mp4 [true gen ...]"""
import sys
import numpy as np
from PIL import Image
from targets import read
rows = [np.concatenate([np.asarray(Image.fromarray(f).resize((240, 160))) for f in read(p)[[0, 10, 21, 32]]], 1) for p in sys.argv[2:]]
Image.fromarray(np.concatenate(rows)).save(sys.argv[1])
