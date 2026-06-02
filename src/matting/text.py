"""文本描述扣图 - 用户描述想扣的物体

基于 Grounding DINO + SAM 的组合实现：
1. Grounding DINO 根据文本描述检测目标物体边界框
2. SAM 基于边界框生成精确的物体掩码
"""
import numpy as np

from . import utils
from .click import _get_predictor


def segment_by_text(
    input_path: str,
    output_path: str,
    text_prompt: str,
    box_threshold: float = 0.3,
    text_threshold: float = 0.25,
) -> str:
    """根据文本描述分割物体

    Args:
        input_path: 输入图片路径
        output_path: 输出图片路径
        text_prompt: 文本描述（如 "a person", "a car"）
        box_threshold: 检测框置信度阈值
        text_threshold: 文本匹配阈值

    Returns:
        输出路径
    """
    image = utils.load_image(input_path)

    import torch

    # 1. Grounding DINO 检测
    boxes = _detect_with_grounding_dino(image, text_prompt, box_threshold, text_threshold)
    if len(boxes) == 0:
        raise RuntimeError(f"未检测到 '{text_prompt}'")

    # 2. SAM 精细分割
    predictor = _get_predictor()
    predictor.set_image(image)

    # 转换 boxes 格式为 SAM 输入
    transformed_boxes = predictor.transform.apply_boxes_torch(
        torch.tensor(boxes, device=predictor.device),
        image.shape[:2],
    )
    masks, scores, _ = predictor.predict_torch(
        point_coords=None,
        point_labels=None,
        boxes=transformed_boxes,
        multimask_output=False,
    )

    # 合并所有检测到的物体掩码
    combined_mask = masks[0][0].cpu().numpy().astype(bool)
    for mask in masks[1:]:
        combined_mask |= mask[0].cpu().numpy().astype(bool)

    # 生成透明背景结果
    matted = utils.apply_mask(image, combined_mask)
    utils.save_image(output_path, matted)

    return output_path


def _detect_with_grounding_dino(
    image: np.ndarray,
    text_prompt: str,
    box_threshold: float,
    text_threshold: float,
) -> list[list[float]]:
    """使用 Grounding DINO 检测目标物体

    注意: Grounding DINO 模型较大，首次使用会自动下载。
    """
    from groundingdino.util.inference import load_model, load_image, predict

    model = _load_grounding_dino_model()

    # 转换图片格式
    image_tensor, _ = load_image(image)

    boxes, logits, phrases = predict(
        model=model,
        image=image_tensor,
        caption=text_prompt,
        box_threshold=box_threshold,
        text_threshold=text_threshold,
    )

    # 转换框格式为 xyxy
    h, w = image.shape[:2]
    xyxy_boxes = []
    for box in boxes:
        cx, cy, bw, bh = box.tolist()
        x1 = (cx - bw / 2) * w
        y1 = (cy - bh / 2) * h
        x2 = (cx + bw / 2) * w
        y2 = (cy + bh / 2) * h
        xyxy_boxes.append([x1, y1, x2, y2])

    return xyxy_boxes


_grounding_model = None


def _load_grounding_dino_model():
    global _grounding_model
    if _grounding_model is not None:
        return _grounding_model

    import os
    import urllib.request

    cache_dir = os.path.expanduser("~/.cache/matting")
    os.makedirs(cache_dir, exist_ok=True)

    config_path = os.path.join(cache_dir, "GroundingDINO_SwinT_OGC.py")
    weights_path = os.path.join(cache_dir, "groundingdino_swint_ogc.pth")

    if not os.path.exists(config_path):
        url_cfg = "https://raw.githubusercontent.com/IDEA-Research/GroundingDINO/main/groundingdino/config/GroundingDINO_SwinT_OGC.py"
        urllib.request.urlretrieve(url_cfg, config_path)

    if not os.path.exists(weights_path):
        url_weights = "https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth"
        print(f"正在下载 Grounding DINO 模型...")
        urllib.request.urlretrieve(url_weights, weights_path)
        print("模型下载完成")

    import torch
    from groundingdino.models import build_model
    from groundingdino.util.slconfig import SLConfig

    args = SLConfig.fromfile(config_path)
    _grounding_model = build_model(args)
    checkpoint = torch.load(weights_path, map_location="cpu")
    _grounding_model.load_state_dict(checkpoint["model"], strict=False)
    _grounding_model.eval()

    return _grounding_model
