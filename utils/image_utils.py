"""
Enhanced image and video utilities for the Road Safety AI pipeline.
"""
import cv2
import numpy as np
from typing import Tuple, Optional, List
from pathlib import Path

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from config import get_logger

logger = get_logger("utils.image_utils")


def resize_image(image: np.ndarray, size: Tuple[int, int] = (640, 640)) -> np.ndarray:
    """Resize image to specific dimensions."""
    return cv2.resize(image, size)


def normalize_image(image: np.ndarray) -> np.ndarray:
    """Normalize image pixels to [0, 1]."""
    return image.astype(np.float32) / 255.0


def convert_to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert BGR image to grayscale."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def letterbox(
    image: np.ndarray,
    new_shape: Tuple[int, int] = (640, 640),
    color: Tuple[int, int, int] = (114, 114, 114),
) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """Resize image with aspect-ratio preservation and padding (letterbox).

    Returns:
        Resized image, scale ratio, (dw, dh) padding.
    """
    h, w = image.shape[:2]
    r = min(new_shape[0] / h, new_shape[1] / w)
    new_unpad = (int(round(w * r)), int(round(h * r)))
    dw = new_shape[1] - new_unpad[0]
    dh = new_shape[0] - new_unpad[1]
    dw, dh = dw // 2, dh // 2

    resized = cv2.resize(image, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = dh, new_shape[0] - new_unpad[1] - dh
    left, right = dw, new_shape[1] - new_unpad[0] - dw
    out = cv2.copyMakeBorder(resized, top, bottom, left, right,
                             cv2.BORDER_CONSTANT, value=color)
    return out, r, (dw, dh)


def apply_clahe(image: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    """Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)."""
    if len(image.shape) == 3:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
        l = clahe.apply(l)
        return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
    else:
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
        return clahe.apply(image)


def denoise(image: np.ndarray, strength: int = 10) -> np.ndarray:
    """Apply non-local means denoising."""
    return cv2.fastNlMeansDenoisingColored(image, None, strength, strength, 7, 21)


def sharpen(image: np.ndarray) -> np.ndarray:
    """Apply unsharp masking for image sharpening."""
    gaussian = cv2.GaussianBlur(image, (0, 0), 3)
    return cv2.addWeighted(image, 1.5, gaussian, -0.5, 0)


def extract_frames(video_path: str, max_frames: Optional[int] = None) -> List[np.ndarray]:
    """Extract frames from a video file.

    Args:
        video_path: Path to the video file.
        max_frames: Maximum number of frames to extract (None = all).

    Returns:
        List of BGR frames.
    """
    frames = []
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.error("Cannot open video: %s", video_path)
        return frames

    count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
        count += 1
        if max_frames and count >= max_frames:
            break

    cap.release()
    logger.info("Extracted %d frames from %s", len(frames), video_path)
    return frames


def create_video_from_frames(
    frames: List[np.ndarray],
    output_path: str,
    fps: float = 25.0,
) -> bool:
    """Create a video file from a list of frames.

    Returns True on success.
    """
    if not frames:
        return False

    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    for frame in frames:
        writer.write(frame)

    writer.release()
    logger.info("Created video %s (%d frames)", output_path, len(frames))
    return True


def validate_image(data: bytes) -> Optional[np.ndarray]:
    """Validate and decode image data. Returns None if invalid."""
    nparr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        logger.warning("Invalid image data received (%d bytes)", len(data))
    return img


def image_to_bytes(image: np.ndarray, ext: str = ".jpg", quality: int = 95) -> bytes:
    """Encode an image to bytes."""
    params = []
    if ext in (".jpg", ".jpeg"):
        params = [cv2.IMWRITE_JPEG_QUALITY, quality]
    elif ext == ".png":
        params = [cv2.IMWRITE_PNG_COMPRESSION, 3]
    success, buffer = cv2.imencode(ext, image, params)
    return buffer.tobytes() if success else b""
