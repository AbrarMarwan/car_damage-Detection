import os
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from flask import Flask, flash, redirect, render_template, request, url_for
from werkzeug.utils import secure_filename

try:
    from ultralytics import YOLO
except ImportError as exc:
    raise ImportError(
        "Missing dependency 'ultralytics'. Install:\n"
        "python -m pip install ultralytics flask opencv-python matplotlib numpy pyyaml pillow"
    ) from exc

app = Flask(__name__)
app.secret_key = "replace-with-a-secure-random-key"

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_FOLDER = BASE_DIR / "uploads"
RESULT_FOLDER = BASE_DIR / "static" / "results"

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "tiff"}

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
RESULT_FOLDER.mkdir(parents=True, exist_ok=True)

# مودل أجزاء السيارة (Segmentation)
PARTS_MODEL_PATH = Path(r"C:\Users\victus\runs\segment\runs\segment\train_custom_parts\weights\best.pt")

# مودل الأضرار (Detection)
DAMAGES_MODEL_PATH = Path(
    r"C:\Users\victus\runs\detect\damage_new_dataset-2\weights\best.pt"
   
)

parts_model = None
damages_model = None

COST_MATRIX = {
    "dent": 250,
    "scratch": 120,
    "crack": 180,
}

PART_FACTOR = {
    "Front-bumper": 1.4,
    "Back-bumper": 1.3,
    "Hood": 1.2,
    "Trunk": 1.1,
    "Front-door": 1.2,
    "Back-door": 1.2,
    "Headlight": 1.5,
    "Tail-light": 1.5,
    "Mirror": 1.0,
    "Roof": 1.3,
    "Front-wheel": 1.1,
    "Back-wheel": 1.1,
    "Windshield": 1.6,
    "Back-windshield": 1.6,
}


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def load_models():
    global parts_model, damages_model

    if parts_model is None:
        if not PARTS_MODEL_PATH.exists():
            raise FileNotFoundError(f"Parts model not found:\n{PARTS_MODEL_PATH}")
        parts_model = YOLO(str(PARTS_MODEL_PATH))

    if damages_model is None:
        if not DAMAGES_MODEL_PATH.exists():
            raise FileNotFoundError(f"Damages model not found:\n{DAMAGES_MODEL_PATH}")
        damages_model = YOLO(str(DAMAGES_MODEL_PATH))


def tensor_to_numpy(tensor):
    if hasattr(tensor, "cpu"):
        tensor = tensor.cpu()
    if hasattr(tensor, "numpy"):
        tensor = tensor.numpy()
    return np.asarray(tensor)


# --------------------------
# PARTS = SEGMENTATION
# --------------------------
def run_parts_segmentation(model, image, confidence=0.35):
    results = model(image, conf=confidence, verbose=False)

    if len(results) == 0:
        return []

    result = results[0]
    masks = result.masks

    if masks is None:
        return []

    names = result.names
    boxes = result.boxes

    entities = []
    mask_data = tensor_to_numpy(masks.data)

    for idx in range(len(mask_data)):
        mask = mask_data[idx]

        mask = cv2.resize(
            mask,
            (image.shape[1], image.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )

        mask = (mask > 0.5).astype(np.uint8)

        class_id = int(boxes.cls[idx])
        label = names[class_id]

        entities.append({
            "label": label,
            "mask": mask,
            "bbox": tuple(tensor_to_numpy(boxes.xyxy[idx])),
        })

    return entities


# --------------------------
# DAMAGES = DETECTION
# --------------------------
def run_damage_detection(model, image, confidence=0.35):
    results = model(
    image,
    conf=0.08,
    iou=0.45,
    max_det=20,
    verbose=False

)

    if len(results) == 0:
        return []

    result = results[0]
    names = result.names
    boxes = result.boxes

    damages = []

    if boxes is None:
        return damages

    for idx in range(len(boxes)):
        cls_id = int(boxes.cls[idx])
        conf = float(boxes.conf[idx])
        x1, y1, x2, y2 = tensor_to_numpy(boxes.xyxy[idx])

        damages.append({
            "label": names[cls_id],
            "confidence": round(conf * 100, 1),
            "bbox": (x1, y1, x2, y2),
        })

    return damages


def compute_overlap(parts, damages):
    assignments = []

    MIN_OVERLAP = 75  # أقل نسبة تداخل مسموحة

    for damage in damages:
        x1, y1, x2, y2 = map(int, damage["bbox"])

        damage_area = max(
            (x2 - x1) * (y2 - y1),
            1
        )

        best_part = None
        best_overlap = 0
        best_overlap_pct = 0

        for part in parts:
            mask = part["mask"]

            region = mask[y1:y2, x1:x2]

            overlap_pixels = np.count_nonzero(region)

            overlap_pct = round(
                (overlap_pixels / damage_area) * 100,
                1
            )

            if overlap_pixels > best_overlap:
                best_overlap = overlap_pixels
                best_overlap_pct = overlap_pct
                best_part = part

        # فلترة الضرر
        if best_overlap_pct >= MIN_OVERLAP:
            assignments.append({
                "damage": damage,
                "part": best_part,
                "overlap_pct": best_overlap_pct,
            })

    return assignments
    assignments = []

    for damage in damages:
        x1, y1, x2, y2 = map(int, damage["bbox"])

        damage_area = max(
            (x2 - x1) * (y2 - y1),
            1
        )

        best_part = None
        best_overlap = 0
        best_overlap_pct = 0

        for part in parts:
            mask = part["mask"]

            region = mask[y1:y2, x1:x2]

            overlap_pixels = np.count_nonzero(region)

            overlap_pct = round(
                (overlap_pixels / damage_area) * 100,
                1
            )

            if overlap_pixels > best_overlap:
                best_overlap = overlap_pixels
                best_overlap_pct = overlap_pct
                best_part = part

        assignments.append({
            "damage": damage,
            "part": best_part,
            "overlap_pct": best_overlap_pct,
        })

    return assignments
    assignments = []

    for damage in damages:
        x1, y1, x2, y2 = map(int, damage["bbox"])

        best_part = None
        best_overlap = 0

        for part in parts:
            mask = part["mask"]

            region = mask[y1:y2, x1:x2]

            overlap = np.count_nonzero(region)

            if overlap > best_overlap:
                best_overlap = overlap
                best_part = part

        assignments.append({
            "damage": damage,
            "part": best_part,
        })

    return assignments


def estimate_cost(assignments):
    costs = []
    total = 0

    for item in assignments:
        damage = item["damage"]
        part = item["part"]

        damage_label = damage["label"]
        base_cost = COST_MATRIX.get(damage_label, 150)

        part_label = part["label"] if part else "Unknown"
        factor = PART_FACTOR.get(part_label, 1.0)

        cost = round(base_cost * factor, 2)

        costs.append({
    "damage_label": damage_label,
    "part_label": part_label,
    "confidence": damage["confidence"],
    "overlap_pct": item["overlap_pct"],
    "estimated_cost": cost,
})

        total += cost

    return costs, total

def build_overlay(image, parts, damages, assignments):
    overlay = image.copy()

    # فقط الأجزاء المرتبطة بضرر مقبول
    damaged_parts = []

    for item in assignments:
        part = item["part"]

        if part is not None and part not in damaged_parts:
            damaged_parts.append(part)

    # تلوين الأجزاء المتضررة فقط
    for part in damaged_parts:
        mask = part["mask"].astype(bool)

        green = np.array([0, 255, 0], dtype=np.uint8)

        overlay[mask] = (
            overlay[mask] * 0.6
            + green * 0.4
        ).astype(np.uint8)

        contours, _ = cv2.findContours(
            part["mask"],
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        if contours:
            cnt = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(cnt)

            cv2.putText(
                overlay,
                part["label"],
                (x, y + h + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

    # رسم فقط الأضرار المقبولة
    for item in assignments:
        damage = item["damage"]

        x1, y1, x2, y2 = map(int, damage["bbox"])

        cv2.rectangle(
            overlay,
            (x1, y1),
            (x2, y2),
            (255, 0, 0),
            2,
        )

        text = (
            f"{damage['label']} "
            f"{damage['confidence']}%"
        )

        cv2.putText(
            overlay,
            text,
            (x1, max(y1 - 10, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )

    return overlay.astype(np.uint8)
    overlay = image.copy()

    # نحدد فقط الأجزاء المرتبطة بضرر
    damaged_parts = []

    for item in assignments:
        part = item["part"]

        if part is not None and part not in damaged_parts:
            damaged_parts.append(part)

    # تلوين الأجزاء المتضررة فقط
    for part in damaged_parts:
        mask = part["mask"].astype(bool)

        green = np.array([0, 255, 0], dtype=np.uint8)

        overlay[mask] = (
            overlay[mask] * 0.6
            + green * 0.4
        ).astype(np.uint8)

        # اسم الجزء
        contours, _ = cv2.findContours(
            part["mask"],
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        if contours:
            cnt = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(cnt)

            cv2.putText(
                overlay,
                part["label"],
                (x, y + h + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

    # رسم الأضرار
    for damage in damages:
        x1, y1, x2, y2 = map(int, damage["bbox"])

        cv2.rectangle(
            overlay,
            (x1, y1),
            (x2, y2),
            (255, 0, 0),
            2,
        )

        text = (
            f"{damage['label']} "
            f"{damage['confidence']}%"
        )

        cv2.putText(
            overlay,
            text,
            (x1, max(y1 - 10, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )

    return overlay.astype(np.uint8)
    overlay = image.copy()

    # أجزاء السيارة
    for part in parts:
        mask = part["mask"].astype(bool)
        overlay[mask] = (
            overlay[mask] * 0.5 + np.array([0, 255, 0]) * 0.5
        )

    # الأضرار
    for damage in damages:
        x1, y1, x2, y2 = map(int, damage["bbox"])

        cv2.rectangle(
            overlay,
            (x1, y1),
            (x2, y2),
            (0, 0, 255),
            2,
        )

        cv2.putText(
            overlay,
            damage["label"],
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )

    return overlay.astype(np.uint8)


def save_image(image, prefix):
    filename = f"{prefix}_{uuid.uuid4().hex[:8]}.png"
    path = RESULT_FOLDER / filename

    cv2.imwrite(
        str(path),
        cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
    )

    return filename


@app.route("/", methods=["GET", "POST"])
def index():
    result_data = None

    if request.method == "POST":
        try:
            load_models()

            uploaded = request.files.get("image")

            if not uploaded or not allowed_file(uploaded.filename):
                flash("Please upload image", "danger")
                return redirect(url_for("index"))

            filename = secure_filename(uploaded.filename)

            image_path = UPLOAD_FOLDER / filename
            uploaded.save(image_path)

            image = cv2.imread(str(image_path))
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            parts = run_parts_segmentation(parts_model, image)
            damages = run_damage_detection(damages_model, image)

            assignments = compute_overlap(parts, damages)

            costs, total_cost = estimate_cost(assignments)

            overlay = build_overlay(
    image,
    parts,
    damages,
    assignments
)

            overlay_filename = save_image(
                overlay,
                "accidentai_result"
            )

            result_data = {
                "overlay_image": overlay_filename,
                "parts_count": len(parts),
                "damages_count": len(damages),
                "costs": costs,
                "total_cost": total_cost,
            }

        except Exception as exc:
            flash(str(exc), "danger")
            return redirect(url_for("index"))

    return render_template("index.html", result=result_data)


if __name__ == "__main__":
    app.run(debug=True)