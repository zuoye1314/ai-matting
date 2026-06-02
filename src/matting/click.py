"""手动扣图 - 点击图片自动识别物体并标注边缘

基于 SAM (Segment Anything Model) 实现。
用户点击图片中的某个点，模型自动分割出该物体。
"""
import cv2
import numpy as np

from . import utils

_predictor = None


def _get_predictor():
    global _predictor
    if _predictor is not None:
        return _predictor

    import torch
    from segment_anything import sam_model_registry, SamPredictor

    sam_checkpoint = _download_model()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    sam = sam_model_registry["vit_h"](checkpoint=sam_checkpoint)
    sam.to(device=device)
    _predictor = SamPredictor(sam)
    return _predictor


def _download_model() -> str:
    """自动下载 SAM 模型权重"""
    import os
    import urllib.request

    cache_dir = os.path.expanduser("~/.cache/matting")
    os.makedirs(cache_dir, exist_ok=True)
    checkpoint = os.path.join(cache_dir, "sam_vit_h_4b8939.pth")

    if not os.path.exists(checkpoint):
        url = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth"
        print(f"正在下载 SAM 模型（~2.4GB），首次下载请耐心等待...")
        urllib.request.urlretrieve(url, checkpoint)
        print("模型下载完成")

    return checkpoint


def segment_by_click(
    input_path: str,
    output_path: str,
    click_point: tuple[int, int] | None = None,
    show: bool = True,
) -> str:
    """点击图片中的物体，自动分割并标注边缘

    Args:
        input_path: 输入图片路径
        output_path: 输出图片路径
        click_point: (x, y) 点击坐标，为 None 则打开交互窗口
        show: 是否显示结果窗口

    Returns:
        输出路径
    """
    image = utils.load_image(input_path)
    predictor = _get_predictor()
    predictor.set_image(image)

    if click_point is None:
        click_point = _interactive_select(image)

    # SAM 预测
    input_point = np.array([click_point])
    input_label = np.array([1])  # 1 表示前景

    masks, scores, _ = predictor.predict(
        point_coords=input_point,
        point_labels=input_label,
        multimask_output=True,
    )

    # 选择得分最高的掩码
    best_mask = masks[scores.argmax()]

    # 标注边缘
    result = utils.draw_contours(image, best_mask, color=(0, 255, 0), thickness=3)

    # 同时生成透明背景结果
    matted = utils.apply_mask(image, best_mask)

    if show:
        _show_result(image, result, click_point)

    # 保存带边缘标注的预览
    preview_path = output_path.rsplit(".", 1)[0] + "_preview.png"
    utils.save_image(preview_path, result)
    utils.save_image(output_path, matted)

    return output_path


def _interactive_select(image: np.ndarray) -> tuple[int, int]:
    """打开 OpenCV 窗口让用户点击选择物体"""
    window_name = "点击物体任意位置 - 按 SPACE 确认 / ESC 取消"
    display = image.copy()
    click_pos = []

    def mouse_callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            click_pos.clear()
            click_pos.append((x, y))
            # 在点击位置画一个红点
            temp = image.copy()
            cv2.circle(temp, (x, y), 5, (0, 0, 255), -1)
            cv2.imshow(window_name, cv2.cvtColor(temp, cv2.COLOR_RGB2BGR))

    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback)
    cv2.imshow(window_name, cv2.cvtColor(display, cv2.COLOR_RGB2BGR))

    while True:
        key = cv2.waitKey(0) & 0xFF
        if key == 32 and click_pos:  # SPACE
            break
        elif key == 27:  # ESC
            raise KeyboardInterrupt("用户取消操作")
    cv2.destroyAllWindows()
    return click_pos[0]


def _show_result(original: np.ndarray, annotated: np.ndarray, click: tuple[int, int]):
    """显示结果对比"""
    cv2.circle(annotated, click, 5, (255, 0, 0), -1)
    combined = np.hstack([original, annotated])
    combined_rgb = cv2.cvtColor(combined, cv2.COLOR_RGB2BGR)
    cv2.imshow("结果: 原图(左) vs 标注结果(右)", combined_rgb)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
