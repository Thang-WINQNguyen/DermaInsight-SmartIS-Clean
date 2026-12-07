import cv2
import numpy as np


def gray_world_white_balance(img_bgr: np.ndarray) -> np.ndarray:
    """Chuan hoa can bang trang Gray World giup on dinh sac to da duoi den moi truong."""
    img_float = img_bgr.astype(np.float32)
    avg_b = np.mean(img_float[:, :, 0])
    avg_g = np.mean(img_float[:, :, 1])
    avg_r = np.mean(img_float[:, :, 2])
    avg_gray = (avg_b + avg_g + avg_r) / 3.0

    img_float[:, :, 0] *= avg_gray / (avg_b + 1e-6)
    img_float[:, :, 1] *= avg_gray / (avg_g + 1e-6)
    img_float[:, :, 2] *= avg_gray / (avg_r + 1e-6)
    return np.clip(img_float, 0, 255).astype(np.uint8)
