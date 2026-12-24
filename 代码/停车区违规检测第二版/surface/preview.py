"""保留集的下半幅与预测并列，查看车身和地面交界处错误。"""

from pathlib import Path

import cv2
import numpy as np

from . import SurfaceModel
from .dataset import HERE, load_dataset, load_example


def main():
    model = SurfaceModel()
    samples = {Path(ex["image"]).stem: ex for ex in load_dataset() if ex["split"] == "test"}
    palette = np.uint8([[52, 40, 31], [127, 154, 75], [35, 210, 255], [252, 250, 246]])
    rows = []
    for key in ["00024_00", "00066_01", "00120_00", "00209_00", "00464_00", "00624_01"]:
        sample = samples[key]
        image, _ = load_example(sample)
        mask = model.predict(image, int(key[-2:]))
        header = np.full((34, image.shape[1] * 2, 3), 20, np.uint8)
        cv2.putText(header, sample["image"], (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .59, (230, 230, 230))
        for i, title in enumerate(["Unknown", "Surface", "Yellow", "White"]):
            x = image.shape[1] + i * 160
            cv2.rectangle(header, (x, 8), (x+24, 26), palette[i].tolist(), -1)
            cv2.putText(header, title, (x+34, 24), cv2.FONT_HERSHEY_SIMPLEX, .58, (230, 230, 230))
        rows.extend((header, np.hstack((image[220:], palette[mask[220:]]))))
    ok, png = cv2.imencode(".png", np.vstack(rows))
    if not ok:
        raise OSError("无法生成分割预览")
    png.tofile(HERE / "preview.png")


if __name__ == "__main__":
    main()
