"""使用 RapidOCR 安装包提供的 PP-OCRv6 单行模型，仅在本地推理。"""
from hashlib import file_digest
from importlib.util import find_spec
import math
from pathlib import Path
import unicodedata

import cv2
import numpy as np


MODEL = "PP-OCRv6_rec_small.onnx"
SHA256 = "6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884"


def weights():
    path = Path(__file__).parents[2]/"weights"/MODEL
    if not path.is_file():
        package = find_spec("rapidocr")
        if package and package.origin:
            path = Path(package.origin).parent/"models"/MODEL
    if not path.is_file():
        raise FileNotFoundError(f"请安装 rapidocr==3.9.2 或在 weights 放入离线权重 {MODEL}")
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError(f"离线权重校验失败 {MODEL}")
    return path


def decode(logits, alphabet):
    ids = logits.argmax(axis=1)
    # CTC 先合并相邻重复字符，再删除空白。同一数字可能被空白分隔为两次。
    take = np.flatnonzero((ids != 0) & np.r_[True, ids[1:] != ids[:-1]])
    text = "".join(alphabet[k] for k in ids[take])
    text = "".join(unicodedata.normalize("NFKC",text).split()).upper()
    text = text.translate(str.maketrans("‐‑−–—", "-----"))
    score = float(logits[take,ids[take]].mean()) if len(take) else 0.
    return text,round(score,5)


class Recognizer:
    def __init__(self):
        import onnxruntime as ort
        options = ort.SessionOptions()
        # 避免两个实时网络与 OCR 争用 CPU。
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning","0")
        self.session = ort.InferenceSession(str(weights()), options, providers=["CPUExecutionProvider"])
        chars = self.session.get_modelmeta().custom_metadata_map["character"].splitlines()
        self.alphabet = [""] + chars + [" "]
        self.input = self.session.get_inputs()[0].name

    def __call__(self, patches):
        if not patches:
            return []
        # 宽度不足的字行保留长宽比，右侧补零。
        batch = np.zeros((len(patches),3,48,320), np.float32)
        for i,p in enumerate(patches):
            width = min(320,math.ceil(p.shape[1]*48/p.shape[0]))
            line = cv2.resize(p,(width,48))
            if line.ndim == 2:
                line = line[:,:,None]
            batch[i,:,:,:width] = line.transpose(2,0,1).astype(np.float32)/127.5-1.
        out, = self.session.run(None,{self.input:batch})
        return [decode(pred,self.alphabet) for pred in out]
