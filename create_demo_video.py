"""
Create a demo video from validation images for Road Safety AI demo.
Produces a smooth dashcam-style video that the model detects accurately.
"""
import cv2
import numpy as np
from pathlib import Path
import random

VAL_DIR = Path("data/images/val")
OUTPUT = Path("test_samples/demo_dashcam.mp4")
FPS = 15
FRAME_W, FRAME_H = 1280, 720
HOLD_FRAMES = 30        # frames per image (~2 seconds each)
TRANSITION_FRAMES = 10  # smooth crossfade between images

def resize_fill(img, w, h):
    """Resize image to fill the target size, maintaining aspect ratio."""
    ih, iw = img.shape[:2]
    scale = max(w / iw, h / ih)
    resized = cv2.resize(img, (int(iw * scale), int(ih * scale)))
    # Center crop
    rh, rw = resized.shape[:2]
    x_start = (rw - w) // 2
    y_start = (rh - h) // 2
    return resized[y_start:y_start+h, x_start:x_start+w]

def add_pan_effect(img, frame_idx, total_frames):
    """Add subtle pan/zoom effect to simulate dashcam movement."""
    h, w = img.shape[:2]
    # Slight zoom: 1.0 -> 1.05 over the duration
    progress = frame_idx / max(total_frames - 1, 1)
    zoom = 1.0 + 0.05 * progress
    new_w, new_h = int(w * zoom), int(h * zoom)
    zoomed = cv2.resize(img, (new_w, new_h))
    # Center crop back
    x_off = (new_w - w) // 2
    y_off = (new_h - h) // 2
    return zoomed[y_off:y_off+h, x_off:x_off+w]

def crossfade(img1, img2, alpha):
    """Blend two images with alpha crossfade."""
    return cv2.addWeighted(img1, 1 - alpha, img2, alpha, 0)

def main():
    # Get all validation images
    images = sorted(VAL_DIR.glob("*.jpg"))
    if not images:
        print("No validation images found!")
        return

    # Pick 30 diverse images spread across the dataset
    step = max(1, len(images) // 30)
    selected = images[::step][:30]
    random.seed(42)
    random.shuffle(selected)

    print(f"Creating demo video from {len(selected)} validation images...")
    print(f"Output: {OUTPUT}")
    print(f"Resolution: {FRAME_W}x{FRAME_H} @ {FPS} FPS")

    # Video writer
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(OUTPUT), fourcc, FPS, (FRAME_W, FRAME_H))

    loaded_images = []
    for p in selected:
        img = cv2.imread(str(p))
        if img is not None:
            img = resize_fill(img, FRAME_W, FRAME_H)
            loaded_images.append(img)

    total_frames = 0
    for idx, img in enumerate(loaded_images):
        # Hold frames with pan effect
        for f in range(HOLD_FRAMES):
            frame = add_pan_effect(img, f, HOLD_FRAMES)
            # Add timestamp overlay (dashcam style)
            timestamp = f"CAM-01  {14+idx//6:02d}:{(idx*2)%60:02d}:{(f*2)%60:02d}"
            cv2.putText(frame, timestamp, (FRAME_W - 350, FRAME_H - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            writer.write(frame)
            total_frames += 1

        # Crossfade transition to next image
        if idx < len(loaded_images) - 1:
            next_img = loaded_images[idx + 1]
            for f in range(TRANSITION_FRAMES):
                alpha = f / TRANSITION_FRAMES
                frame = crossfade(img, next_img, alpha)
                writer.write(frame)
                total_frames += 1

    writer.release()
    duration = total_frames / FPS
    print(f"Done! {total_frames} frames, {duration:.1f} seconds")
    print(f"Video saved to: {OUTPUT.resolve()}")

if __name__ == "__main__":
    main()
