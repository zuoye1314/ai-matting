"""AI 智能扣图 - 自动去除背景"""
import os
import numpy as np
from PIL import Image

_CACHE_DIR = os.path.expanduser("~/.cache/matting")
_MODEL_PATH = os.path.join(_CACHE_DIR, "birefnet-general.onnx")
_sessions = {}


def _ensure_model() -> str:
    if os.path.exists(_MODEL_PATH):
        return _MODEL_PATH
    candidates = [
        os.path.expanduser("~/Downloads/BiRefNet-general-epoch_244.onnx"),
        os.path.expanduser("~/下载/BiRefNet-general-epoch_244.onnx"),
    ]
    for src in candidates:
        if os.path.exists(src):
            os.makedirs(_CACHE_DIR, exist_ok=True)
            import shutil
            shutil.copy2(src, _MODEL_PATH)
            print(f"已将模型从 {src} 复制到 {_MODEL_PATH}")
            return _MODEL_PATH
    raise FileNotFoundError(
        f"请将 BiRefNet-general-epoch_244.onnx 放置到:\n  {_MODEL_PATH}")


def _preprocess(img: Image.Image) -> np.ndarray:
    img = img.resize((1024, 1024), Image.LANCZOS)
    arr = np.array(img, dtype=np.float32)
    arr /= max(np.max(arr), 1e-6)
    mean = np.array((0.485, 0.456, 0.406), dtype=np.float32)
    std = np.array((0.229, 0.224, 0.225), dtype=np.float32)
    arr = (arr - mean) / std
    return arr.transpose(2, 0, 1)[None].astype(np.float32)


def _load_session():
    if "birefnet" not in _sessions:
        import onnxruntime
        model_path = _ensure_model()
        _sessions["birefnet"] = onnxruntime.InferenceSession(model_path)
    return _sessions["birefnet"]


def remove_background(input_path: str, output_path: str) -> str:
    img = Image.open(input_path).convert("RGB")
    orig_w, orig_h = img.size

    input_arr = _preprocess(img)
    sess = _load_session()
    outputs = sess.run(None, {"input_image": input_arr})

    mask = outputs[0][0, 0]
    mask = 1.0 / (1.0 + np.exp(-mask))
    mask = (mask - mask.min()) / (mask.max() - mask.min() + 1e-6)
    mask = (mask * 255).astype(np.uint8)
    mask_img = Image.fromarray(mask, mode="L").resize(
        (orig_w, orig_h), Image.LANCZOS
    )

    final = Image.composite(
        img, Image.new("RGBA", (orig_w, orig_h), (0, 0, 0, 0)), mask_img
    )

    output_path = _ensure_png(output_path)
    final.save(output_path)
    return output_path


def _ensure_png(path: str) -> str:
    return path if path.lower().endswith(".png") else path.rsplit(".", 1)[0] + ".png"
