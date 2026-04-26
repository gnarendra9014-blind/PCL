"""
Road Safety AI - Large Synthetic Dataset Generator
===================================================
Generates 1000 diverse synthetic road images with:
  - 800 training images
  - 200 validation images
  - Varied road textures, lighting, damage types
  - Multiple potholes, cracks, and damage per image
"""
import os
import cv2
import numpy as np
import random
import shutil

# ── Config ─────────────────────────────────────────────────────────
TRAIN_COUNT = 800
VAL_COUNT = 200
IMG_SIZE = 640

DIRS = [
    "data/images/train", "data/images/val",
    "data/labels/train", "data/labels/val",
]


def clean_and_create_dirs():
    """Remove old data and create fresh directories."""
    for d in DIRS:
        if os.path.exists(d):
            shutil.rmtree(d)
        os.makedirs(d, exist_ok=True)
    print(f"[OK] Cleaned and created data directories")


def random_road_background():
    """Generate a realistic-looking road background with texture."""
    img = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)

    # Sky (top 40%)
    sky_color = random.choice([
        (200, 180, 140),  # blue sky
        (180, 170, 150),  # overcast
        (100, 90, 80),    # dark/cloudy
        (220, 200, 170),  # bright day
    ])
    img[:int(IMG_SIZE * 0.4), :] = sky_color

    # Road surface (bottom 60%) with varied grey tones
    road_base = random.randint(60, 130)
    road_variation = random.randint(5, 20)
    road_color = (road_base, road_base + random.randint(-5, 5), road_base + random.randint(-5, 5))
    img[int(IMG_SIZE * 0.4):, :] = road_color

    # Add road texture noise
    noise = np.random.randint(0, road_variation, (IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    img = cv2.add(img, noise)

    # Road markings (sometimes)
    if random.random() > 0.4:
        # Center line (dashed or solid)
        cx = IMG_SIZE // 2 + random.randint(-30, 30)
        if random.random() > 0.5:
            # Solid line
            cv2.line(img, (cx, int(IMG_SIZE * 0.4)), (cx, IMG_SIZE), (200, 200, 200), 2)
        else:
            # Dashed line
            for y in range(int(IMG_SIZE * 0.4), IMG_SIZE, 40):
                cv2.line(img, (cx, y), (cx, min(y + 20, IMG_SIZE)), (200, 200, 200), 2)

    # Side road edges (sometimes)
    if random.random() > 0.5:
        edge_x_left = random.randint(30, 100)
        edge_x_right = IMG_SIZE - random.randint(30, 100)
        cv2.line(img, (edge_x_left, int(IMG_SIZE * 0.4)), (edge_x_left, IMG_SIZE), (180, 180, 180), 1)
        cv2.line(img, (edge_x_right, int(IMG_SIZE * 0.4)), (edge_x_right, IMG_SIZE), (180, 180, 180), 1)

    # Random brightness variation
    brightness = random.randint(-20, 20)
    if brightness > 0:
        img = cv2.add(img, np.full_like(img, brightness))
    elif brightness < 0:
        img = cv2.subtract(img, np.full_like(img, abs(brightness)))

    return img


def add_pothole(img):
    """Add a realistic pothole (dark elliptical depression with rough edges)."""
    h, w = img.shape[:2]
    road_top = int(h * 0.45)

    cx = random.randint(80, w - 80)
    cy = random.randint(road_top + 30, h - 30)
    rx = random.randint(15, 70)
    ry = random.randint(10, 50)

    # Dark fill with slight color variation
    dark_val = random.randint(10, 50)
    pothole_color = (dark_val, dark_val + random.randint(-5, 5), dark_val + random.randint(-5, 10))

    # Draw main pothole body
    cv2.ellipse(img, (cx, cy), (rx, ry), random.randint(-15, 15), 0, 360, pothole_color, -1)

    # Add rough edges (irregular boundary)
    num_bumps = random.randint(3, 8)
    for _ in range(num_bumps):
        bx = cx + random.randint(-rx, rx)
        by = cy + random.randint(-ry, ry)
        br = random.randint(3, 12)
        bump_color = (dark_val + random.randint(0, 20),) * 3
        cv2.circle(img, (bx, by), br, bump_color, -1)

    # Add shadow ring around pothole
    shadow_color = (dark_val + 15, dark_val + 15, dark_val + 15)
    cv2.ellipse(img, (cx, cy), (rx + 3, ry + 3), 0, 0, 360, shadow_color, 2)

    # YOLO label (normalized)
    bw = (rx * 2 + 6) / w
    bh = (ry * 2 + 6) / h
    ncx = cx / w
    ncy = cy / h
    return f"0 {ncx:.4f} {ncy:.4f} {bw:.4f} {bh:.4f}"


def add_crack(img):
    """Add a realistic crack (jagged dark line with branches)."""
    h, w = img.shape[:2]
    road_top = int(h * 0.45)

    # Start point
    x1 = random.randint(50, w - 50)
    y1 = random.randint(road_top + 20, h - 50)

    # Generate jagged path
    points = [(x1, y1)]
    num_segments = random.randint(4, 12)
    for _ in range(num_segments):
        dx = random.randint(-40, 40)
        dy = random.randint(-30, 30)
        nx = max(10, min(w - 10, points[-1][0] + dx))
        ny = max(road_top, min(h - 10, points[-1][1] + dy))
        points.append((nx, ny))

    # Draw main crack line
    crack_darkness = random.randint(10, 45)
    crack_color = (crack_darkness,) * 3
    thickness = random.randint(2, 5)
    for i in range(len(points) - 1):
        cv2.line(img, points[i], points[i + 1], crack_color, thickness)

    # Add branches (smaller cracks splitting off)
    num_branches = random.randint(0, 4)
    for _ in range(num_branches):
        branch_start = random.choice(points)
        branch_end = (
            branch_start[0] + random.randint(-30, 30),
            branch_start[1] + random.randint(-20, 20),
        )
        branch_end = (max(5, min(w - 5, branch_end[0])), max(road_top, min(h - 5, branch_end[1])))
        cv2.line(img, branch_start, branch_end, crack_color, max(1, thickness - 1))

    # Bounding box
    all_x = [p[0] for p in points]
    all_y = [p[1] for p in points]
    x_min = max(0, min(all_x) - 5)
    x_max = min(w, max(all_x) + 5)
    y_min = max(0, min(all_y) - 5)
    y_max = min(h, max(all_y) + 5)

    bw = max(15, x_max - x_min)
    bh = max(15, y_max - y_min)
    cx = (x_min + bw / 2) / w
    cy = (y_min + bh / 2) / h
    return f"1 {cx:.4f} {cy:.4f} {bw / w:.4f} {bh / h:.4f}"


def add_damage(img):
    """Add general road damage (irregular dark patch with debris texture)."""
    h, w = img.shape[:2]
    road_top = int(h * 0.45)

    cx = random.randint(60, w - 60)
    cy = random.randint(road_top + 20, h - 30)

    # Irregular polygon shape
    num_vertices = random.randint(5, 10)
    max_radius = random.randint(20, 60)
    pts = []
    for i in range(num_vertices):
        angle = 2 * np.pi * i / num_vertices + random.uniform(-0.3, 0.3)
        r = max_radius * random.uniform(0.5, 1.0)
        px = int(cx + r * np.cos(angle))
        py = int(cy + r * np.sin(angle))
        px = max(5, min(w - 5, px))
        py = max(road_top, min(h - 5, py))
        pts.append([px, py])
    pts = np.array(pts, dtype=np.int32)

    # Fill with dark color
    dark_val = random.randint(15, 55)
    damage_color = (dark_val, dark_val + random.randint(-10, 10), dark_val + random.randint(-5, 5))
    cv2.fillPoly(img, [pts], damage_color)

    # Add debris texture
    for _ in range(random.randint(5, 15)):
        dx = cx + random.randint(-max_radius, max_radius)
        dy = cy + random.randint(-max_radius, max_radius)
        debris_r = random.randint(1, 5)
        debris_color = (random.randint(30, 80),) * 3
        cv2.circle(img, (dx, dy), debris_r, debris_color, -1)

    # Bounding box from polygon
    x_min = max(0, pts[:, 0].min() - 3)
    x_max = min(w, pts[:, 0].max() + 3)
    y_min = max(0, pts[:, 1].min() - 3)
    y_max = min(h, pts[:, 1].max() + 3)

    bw = max(15, x_max - x_min)
    bh = max(15, y_max - y_min)
    ncx = (x_min + bw / 2) / w
    ncy = (y_min + bh / 2) / h
    return f"2 {ncx:.4f} {ncy:.4f} {bw / w:.4f} {bh / h:.4f}"


def create_image(img_path, label_path):
    """Generate one synthetic road image with random damage."""
    img = random_road_background()
    labels = []

    # Randomly add 1-4 damage instances per image
    num_damages = random.choices([1, 2, 3, 4], weights=[30, 40, 20, 10])[0]

    for _ in range(num_damages):
        damage_type = random.choices(
            ["pothole", "crack", "damage"],
            weights=[45, 35, 20]  # potholes most common
        )[0]

        if damage_type == "pothole":
            labels.append(add_pothole(img))
        elif damage_type == "crack":
            labels.append(add_crack(img))
        else:
            labels.append(add_damage(img))

    # 10% chance of a clean road (no damage - negative sample)
    if random.random() < 0.10:
        labels = []
        img = random_road_background()

    # Apply random augmentation
    # Random blur
    if random.random() > 0.6:
        ksize = random.choice([3, 5])
        img = cv2.GaussianBlur(img, (ksize, ksize), 0)

    # Random noise
    if random.random() > 0.7:
        noise_level = random.randint(5, 20)
        noise = np.random.randint(0, noise_level, img.shape, dtype=np.uint8)
        img = cv2.add(img, noise)

    # Save
    cv2.imwrite(img_path, img)
    with open(label_path, "w") as f:
        f.write("\n".join(labels))


# ── Main ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n========================================")
    print("  Road Safety AI - Dataset Generator")
    print("  Total: 1000 images (800 train + 200 val)")
    print("========================================\n")

    clean_and_create_dirs()

    print(f"Generating {TRAIN_COUNT} training images...")
    for i in range(TRAIN_COUNT):
        create_image(
            f"data/images/train/road_{i:04d}.jpg",
            f"data/labels/train/road_{i:04d}.txt",
        )
        if (i + 1) % 100 == 0:
            print(f"  Training: {i + 1}/{TRAIN_COUNT}")

    print(f"\nGenerating {VAL_COUNT} validation images...")
    for i in range(VAL_COUNT):
        create_image(
            f"data/images/val/road_{i:04d}.jpg",
            f"data/labels/val/road_{i:04d}.txt",
        )
        if (i + 1) % 50 == 0:
            print(f"  Validation: {i + 1}/{VAL_COUNT}")

    # Count stats
    total_labels = 0
    class_counts = {0: 0, 1: 0, 2: 0}
    for split in ["train", "val"]:
        for fname in os.listdir(f"data/labels/{split}"):
            with open(f"data/labels/{split}/{fname}") as f:
                lines = [l.strip() for l in f if l.strip()]
                total_labels += len(lines)
                for line in lines:
                    cls_id = int(line.split()[0])
                    class_counts[cls_id] += 1

    print(f"\n========================================")
    print(f"  [OK] Dataset generation complete!")
    print(f"========================================")
    print(f"  Total images:      1000")
    print(f"  Total annotations: {total_labels}")
    print(f"  - Potholes:        {class_counts[0]}")
    print(f"  - Cracks:          {class_counts[1]}")
    print(f"  - Damage:          {class_counts[2]}")
    print(f"========================================\n")
