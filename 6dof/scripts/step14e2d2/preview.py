"""Fixed first/middle/last validation views from each trajectory. Server only."""
import numpy as np
from PIL import Image, ImageDraw

from .experiment import GROUPS


def preview(folder):
    canvas = Image.new("RGB", (6*162, 9*122+20), "white")
    draw = ImageDraw.Draw(canvas)
    ids = None
    for col, label in enumerate(("GT", *GROUPS)):
        draw.text((col*162+65, 2), label, fill="black")
        path = folder / f"{'G0' if col == 0 else label}-F_val_160x120.npz"
        with np.load(path, allow_pickle=False) as cache:
            if ids is None:
                ids = cache["ids"]
            np.testing.assert_array_equal(cache["ids"], ids)
            imgs = cache["GT" if col == 0 else "P2_shared"]
            assert imgs.shape == (45, 120, 160, 3) and np.isfinite(imgs).all()
            for row, k in enumerate([0, 7, 14, 15, 22, 29, 30, 37, 44]):
                img = Image.fromarray(np.rint(255 * imgs[k].clip(0, 1)).astype("uint8"))
                canvas.paste(img, (162*col, 20+122*row))
    canvas.save(folder / "preview.png")
