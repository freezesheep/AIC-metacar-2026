"""两种运行环境共享 BGR 预处理与检测解码。默认 CPU 不加载 PyTorch。"""
import hashlib
import os
from importlib.util import find_spec

import onnxruntime as ort

from corpus import ROOT, WEIGHTS


def select_device(device):
    if device != "auto":
        return device
    if find_spec("torch") and find_spec("ultralytics"):
        import torch
        if torch.cuda.is_available():
            return "torch"
    return "cpu"


def network(path, threads, device, classes):
    if device == "torch":
        return TorchModel(path.stem, classes)
    if device not in ("cpu", "cuda") or threads < 1:
        raise ValueError(f"推理设备或线程数无效 {device}, {threads}")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    providers = ["CPUExecutionProvider"]
    if device == "cuda":
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("此 ONNX Runtime 未启用 CUDA。可用 CPU 或选择带 PyTorch CUDA 的解释器。")
        providers.insert(0, "CUDAExecutionProvider")
    session = ort.InferenceSession(str(path), sess_options=opts, providers=providers)
    if session.get_providers()[0] != providers[0]:
        raise RuntimeError("所选推理设备未启用")
    name = session.get_inputs()[0].name
    return lambda x: session.run(None, {name: x})


# 仅加载已在本目录训练并核对过的权重。重训时需同步更新摘要。
PT_HASHES = {
    "parking": "4a6834185efd34be7f337baf8aaa9b89bf928f76459a4d7bddf8ea41fb40f736",
    "obstacles": "842c4e98064e16efe47afef67e3f213a16c9956af64a6bbc9511c63d4f10d77e",
}


class TorchModel:
    """相同模型的 FP32 CUDA 分支。每个实例由感知主线程顺序调用。"""

    def __init__(self, stem, classes):
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("torch 模式需要 CUDA 版 PyTorch 和可用显卡")
        path = WEIGHTS / (stem + ".pt")
        if hashlib.sha256(path.read_bytes()).hexdigest() != PT_HASHES[stem]:
            raise ValueError(f"PyTorch 模型未通过校验 {path}")
        os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".config"))
        os.environ.setdefault("YOLO_OFFLINE", "true")
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        from ultralytics import YOLO

        self.torch = torch
        self.model = YOLO(str(path)).model.eval().cuda()
        if tuple(self.model.names[i] for i in range(len(self.model.names))) != tuple(classes):
            raise ValueError("GPU 模型的类别与解码器不一致")
        self.model.fuse(verbose=False)
        head = self.model.model[-1]
        head.export, head.format = True, "onnx"
        self.stream = torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        self.cache = {}
        # 在初始化阶段完成图捕获，避免首次出现暖色候选时突然增加帧延迟。
        shapes = [(256,512), (128,192)] if stem == "parking" else [(256,640)]
        with torch.inference_mode(), torch.cuda.stream(self.stream):
            for height,width in shapes:
                for size in self._batches(height, width):
                    shape = (size, 3, height, width)
                    self.cache[shape] = self._capture(shape)
            self.stream.synchronize()

    @staticmethod
    def _batches(h,w):
        # 前视与另外三路常交替刷新。只对真实的新画面做推理，少量锥桶也不必补到 12 张。
        return {(256,512):(1,3,4), (256,640):(1,3,4), (128,192):(3,12)}.get((h,w), ())

    def _capture(self, shape):
        torch = self.torch
        buf = torch.zeros(shape, device="cuda")
        # TF32 在置信度门限附近会造成候选丢失或改变 NMS 顺序。
        # 仅限捕获期间关闭，图回放沿用已选择的卷积核，不改变外部程序的设置。
        with torch.backends.cudnn.flags(enabled=True, benchmark=False, allow_tf32=False):
            for _ in range(3):
                self.model(buf)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=self.stream):
                out = self.model(buf)
        # 另一种分辨率会重建检测头网格。保持图捕获时的显存地址有效。
        head = self.model.model[-1]
        return graph, buf, out, head.anchors, head.strides

    def __call__(self, x):
        torch = self.torch
        n, c, h, w = x.shape
        # 选可容纳本批的最小计算图。末批补位仅限 eval 模式，永不解码填充项。
        capacity = next((b for b in self._batches(h,w) if n <= b and (b,c,h,w) in self.cache), 0)
        with torch.inference_mode(), torch.cuda.stream(self.stream):
            batch = torch.from_numpy(x)
            if 0 < n <= capacity:
                shape = (capacity,c,h,w)
                graph, buf, out, *_ = self.cache[shape]
                buf[:n].copy_(batch)
                graph.replay()
            else:
                with torch.backends.cudnn.flags(enabled=True, benchmark=False, allow_tf32=False):
                    out = self.model(batch.cuda())
            tensors = out if isinstance(out, tuple) else (out,)
            return [y[:n].cpu().numpy() for y in tensors]
