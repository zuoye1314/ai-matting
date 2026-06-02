"""图像工具函数"""
import cv2
import numpy as np
from PIL import Image


def load_image(path: str) -> np.ndarray:
    """加载图片为 RGB numpy 数组"""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"无法加载图片: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def save_image(path: str, image: np.ndarray):
    """保存图片（自动处理 alpha 通道）"""
    if image.shape[-1] == 4:
        cv2.imwrite(path, cv2.cvtColor(image, cv2.COLOR_RGBA2BGRA))
    else:
        cv2.imwrite(path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))


def overlay_mask(image: np.ndarray, mask: np.ndarray, color=(0, 255, 0), alpha=0.5) -> np.ndarray:
    """在图片上叠加半透明掩码"""
    overlay = image.copy()
    colored_mask = np.zeros_like(image)
    colored_mask[mask > 0] = color
    overlay = cv2.addWeighted(overlay, 1 - alpha, colored_mask, alpha, 0)
    return overlay


def draw_contours(image: np.ndarray, mask: np.ndarray, color=(0, 255, 0), thickness=2) -> np.ndarray:
    """在图片上绘制物体边缘轮廓"""
    contours, _ = cv2.findContours(
        (mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    return cv2.drawContours(image.copy(), contours, -1, color, thickness)


def apply_mask(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """将掩码应用到图片，生成透明背景"""
    if mask.dtype != np.uint8:
        mask = (mask > 0).astype(np.uint8) * 255
    result = cv2.cvtColor(image, cv2.COLOR_RGB2RGBA)
    result[:, :, 3] = mask
    return result
