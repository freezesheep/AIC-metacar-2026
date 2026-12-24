"""只在本进程改变橙锥分割时的竖向闭运算。相机、路线、车和锥的位置保持不变。"""
import json
from unittest.mock import patch

import cv2
import numpy as np

from vision_cases import HERE, drive_case
from perception import hazards

class ConeCV:
    def __init__(self, rows):
        self.rows = rows

    def __getattr__(self, name):
        return getattr(cv2, name)

    def morphologyEx(self, src, op, kernel, *args, **kwargs):
        if kernel.shape == (11, 1) and op == cv2.MORPH_CLOSE:
            kernel = np.ones((self.rows,1), np.uint8)
        return cv2.morphologyEx(src,op,kernel,*args,**kwargs)

if __name__ == "__main__":
    layout=[("cone",17,0),("cone",24,-3),("cone",29,0)]
    data = {}
    for rows in (11,7,5,3):
        with patch.object(hazards, "cv2", ConeCV(rows)):
            out = drive_case(layout, textured=True)
        data[str(rows)]=out
        print(rows,out["complete"],out["duration_s"],out["body_clearance_m"],out["ego_x_first_confirmed_m"])
    (HERE/"cone_results.json").write_text(json.dumps(data, ensure_ascii=False,indent=2),encoding="utf8")

