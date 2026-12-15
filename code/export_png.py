"""export_png.py - Crop36 train crops as PNG files (input of the StyleGAN2-ADA dataset tool)."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA  # noqa: E402

out = DATA / "crop36_png"
out.mkdir(parents=True, exist_ok=True)
x = np.load(DATA / "crop36_64.npz", allow_pickle=True)["x_train"]
for i, im in enumerate(x):
    Image.fromarray(im, "L").save(out / f"{i:06d}.png")
print(f"{len(x)} png -> {out}")
