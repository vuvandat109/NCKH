"""Predict a class and softmax score using a saved CNN checkpoint."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from train import build


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    cfg = json.loads((args.results / "config.json").read_text())
    model = build(cfg["size"], len(cfg["classes"]))
    model.load_weights(args.results / "best.weights.h5")
    with Image.open(args.image) as img:
        x = np.asarray(
            img.convert("RGB").resize(
                (cfg["size"],) * 2, Image.Resampling.NEAREST
            ),
            dtype="float32",
        ) / 255
    prob = model.predict_on_batch(x[None])[0]
    print(cfg["classes"][prob.argmax()], f"{prob.max():.2%}")


if __name__ == "__main__":
    main()
