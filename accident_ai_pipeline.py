import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO


@dataclass
class SegmentationEntity:
    source: str
    class_id: int
    label: str
    confidence: float
    mask: np.ndarray
    area: int
    bbox: tuple[float, float, float, float]
    polygon: np.ndarray | None = None


@dataclass
class DamageAssignment:
    damage: SegmentationEntity
    primary_part: SegmentationEntity | None
    overlap_area: int
    overlap_pct: float
    overlaps: list[tuple[SegmentationEntity, int, float]]


def tensor_to_numpy(tensor: Any) -> np.ndarray:
    """Convert a tensor-like mask or box to a NumPy array."""
    if hasattr(tensor, "cpu"):
        tensor = tensor.cpu()
    if hasattr(tensor, "numpy"):
        tensor = tensor.numpy()
    return np.asarray(tensor)


def build_color_map(names: list[str]) -> dict[str, tuple[int, int, int]]:
    """Build a distinct color map based on class names for visual appeal."""
    colors = {}
    for idx, name in enumerate(names):
        rng = np.random.default_rng(abs(hash(name)) % (2**32))
        colors[name] = tuple(int(x) for x in rng.uniform(60, 255, size=3))
    return colors


def run_segmentation(
    model: YOLO,
    image: np.ndarray,
    source: str,
    min_confidence: float,
    max_detections: int,
) -> list[SegmentationEntity]:
    results = model(image, conf=min_confidence, iou=0.45, max_det=max_detections, verbose=False)
    if len(results) == 0:
        return []

    result = results[0]
    names = result.names if hasattr(result, "names") else {}
    masks = getattr(result, "masks", None)
    entities: list[SegmentationEntity] = []

    if masks is None:
        return []

    boxes = getattr(result, "boxes", None)
    mask_data = tensor_to_numpy(masks.data)
    mask_polygons = []
    try:
        mask_polygons = masks.xy
    except Exception:
        mask_polygons = [None] * len(mask_data)

    for idx in range(len(mask_data)):
        mask = mask_data[idx]
        
        # 🎯 خطوة هندسية هامة: إعادة تحجيم القناع ليطابق أبعاد الصورة الأصلية تماماً لمنع أخطاء الحوسبة البكسلية
        if mask.shape[:2] != image.shape[:2]:
            mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
            
        if mask.ndim == 3 and mask.shape[0] == 1:
            mask = mask[0]
            
        mask = np.asarray(mask > 0.5, dtype=np.uint8)
        if mask.sum() == 0:
            continue

        confidence = 0.0
        class_id = int(idx)
        bbox = (0.0, 0.0, 0.0, 0.0)
        if boxes is not None and len(boxes.data) > idx:
            class_id = int(tensor_to_numpy(boxes.cls[idx]).item())
            confidence = float(tensor_to_numpy(boxes.conf[idx]).item())
            xyxy = tensor_to_numpy(boxes.xyxy[idx])
            bbox = tuple(float(v) for v in xyxy)

        label = names.get(class_id, f"class_{class_id}")
        polygon = None
        if idx < len(mask_polygons) and mask_polygons[idx] is not None:
            polygon = np.asarray(mask_polygons[idx], dtype=np.float32)

        entity = SegmentationEntity(
            source=source,
            class_id=class_id,
            label=label,
            confidence=confidence,
            mask=mask,
            area=int(mask.sum()),
            bbox=bbox,
            polygon=polygon,
        )
        entities.append(entity)

    return entities


def compute_damage_assignments(
    parts: list[SegmentationEntity],
    damages: list[SegmentationEntity],
) -> list[DamageAssignment]:
    assignments: list[DamageAssignment] = []
    for damage in damages:
        overlaps: list[tuple[SegmentationEntity, int, float]] = []
        for part in parts:
            # تقاطع بكسلي ذكي (Intersection)
            intersection = np.logical_and(damage.mask, part.mask)
            inter_area = int(np.count_nonzero(intersection))
            if inter_area <= 0:
                continue
            overlap_pct = 100.0 * inter_area / max(damage.area, 1)
            overlaps.append((part, inter_area, overlap_pct))

        overlaps.sort(key=lambda item: item[1], reverse=True)
        primary_part = overlaps[0][0] if overlaps else None
        primary_overlap_area = overlaps[0][1] if overlaps else 0
        primary_overlap_pct = overlaps[0][2] if overlaps else 0.0

        assignments.append(
            DamageAssignment(
                damage=damage,
                primary_part=primary_part,
                overlap_area=primary_overlap_area,
                overlap_pct=primary_overlap_pct,
                overlaps=overlaps,
            )
        )
    return assignments


def format_report(assignments: list[DamageAssignment], parts_count: int) -> str:
    lines: list[str] = ["\n" + "="*50, "📊 AccidentAI Damage Assessment Report", "="*50 + "\n"]
    if len(assignments) == 0:
        lines.append("✅ No damage detections were found in the image.")
        if parts_count == 0:
            lines.append("⚠️ No car-part instances were found either. Please check image quality.")
        return "\n".join(lines)

    if parts_count == 0:
        lines.append("⚠️ Warning: No car part detections were found. Damage-part assignment is unavailable.\n")

    for assignment in assignments:
        damage = assignment.damage
        if assignment.primary_part is None:
            lines.append(
                f"🚨 Detected [{damage.label}] with {damage.confidence * 100:.1f}% confidence, but it lies in an unclassified zone."
            )
            continue

        primary = assignment.primary_part
        lines.append(
            f"💥 Detected [{damage.label}] on [{primary.label}] with {damage.confidence * 100:.1f}% confidence "
            f"({assignment.overlap_pct:.1f}% of damage pixels overlap)."
        )
        if len(assignment.overlaps) > 1:
            detail_lines = []
            for part, inter_area, overlap_pct in assignment.overlaps[1:3]:
                detail_lines.append(
                    f"    - Spills onto {part.label}: {overlap_pct:.1f}% overlap ({inter_area} px)"
                )
            if detail_lines:
                lines.append("\n".join(detail_lines))

    lines.append("\n" + "="*50)
    return "\n".join(lines)


def visualize_results(
    image: np.ndarray,
    parts: list[SegmentationEntity],
    damages: list[SegmentationEntity],
    assignments: list[DamageAssignment],
    title: str = "AccidentAI Smart Segmentation Output",
) -> None:

    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    overlay = np.zeros_like(rgb_image, dtype=np.uint8)

    color_map = build_color_map(
        [*{entity.label for entity in parts + damages}]
    )

    # نخزن فقط الأجزاء المرتبطة فعلياً بضرر
    damaged_parts = {}

    for assignment in assignments:
        if assignment.primary_part is not None:
            part = assignment.primary_part
            damaged_parts[part.label] = part

    # رسم الأجزاء المتضررة فقط
    for entity in damaged_parts.values():
        color = (0, 255, 0)  # أخضر للأجزاء المتضررة

        overlay[entity.mask.astype(bool)] = color

    # رسم الأضرار فوق الجزء
    for entity in damages:
        color = (255, 0, 0)  # أزرق للأضرار

        overlay[entity.mask.astype(bool)] = color

    # دمج الصورة مع الأقنعة
    blended = cv2.addWeighted(
        rgb_image,
        0.75,
        overlay,
        0.35,
        0
    )

    # رسم الحدود + النصوص
    for assignment in assignments:

        damage = assignment.damage
        part = assignment.primary_part

        # بوكس الضرر
        x1, y1, x2, y2 = map(int, damage.bbox)

        cv2.rectangle(
            blended,
            (x1, y1),
            (x2, y2),
            (255, 0, 0),
            2
        )

        damage_text = (
            f"{damage.label} "
            f"{damage.confidence*100:.0f}%"
        )

        cv2.putText(
            blended,
            damage_text,
            (x1, max(y1 - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        # اسم الجزء المتضرر فقط
        if part is not None:

            contours, _ = cv2.findContours(
                part.mask,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )

            if contours:
                c = max(contours, key=cv2.contourArea)

                x, y, w, h = cv2.boundingRect(c)

                cv2.putText(
                    blended,
                    part.label,
                    (x, y + h + 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

    plt.figure(figsize=(14, 9))
    plt.imshow(blended)
    plt.axis("off")
    plt.title(
        title,
        fontsize=14,
        fontweight="bold"
    )

    plt.tight_layout()
    plt.show()


def validate_file(path: str, description: str) -> str:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"❌ {description} not found at: {path}\nPlease check the path configuration.")
    return path


def find_default_image() -> str | None:
    candidate_dirs = [
        Path("E:/EMC/accident_dataset/val/images"),
        Path("E:/EMC/accident_dataset/train/images"),
        Path("accident_dataset/val/images"),
        Path("accident_dataset/train/images"),
        Path("."),
    ]
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    for base_dir in candidate_dirs:
        if not base_dir.is_dir():
            continue
        for image_path in sorted(base_dir.iterdir()):
            if image_path.suffix.lower() in image_extensions and image_path.is_file():
                return str(image_path.resolve())
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AccidentAI Plug-in segmentation pipeline for damage-to-part mapping.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "image",
        nargs="?",
        default=None,
        help="Path to the crash image to analyze. If omitted, the script searches common dataset folders.",
    )
    
    # 🎯 تعديل مسارات الأوزان الافتراضية لتشير مباشرة إلى المجلدات الفعلية التي حفظها كرت الشاشة عندكِ
    parser.add_argument(
        "--parts-model",
        default=r"C:\Users\victus\runs\segment\train-11\weights\best.pt",
        help="Path to the trained car parts YOLOv8-seg model.",
    )
    parser.add_argument(
        "--damages-model",
        default=r"C:\Users\victus\runs\segment\train-12\weights\best.pt", # تأكدي من رقم مجلد تدريب الأضرار وتعديله إن اختلف
        help="Path to the trained car damages YOLOv8-seg model.",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.30, # عتبة ثقة (30%) تضمن استخلاص أدق التفاصيل والصدمات الصغيرة للكرت المنفصل
        help="Minimum confidence threshold for segmentation detections.",
    )
    parser.add_argument(
        "--max-det",
        type=int,
        default=100,
        help="Maximum number of detections per model.",
    )
    parser.add_argument(
        "--no-visualize",
        action="store_true",
        help="Skip the matplotlib overlay display.",
    )
    args = parser.parse_args()

    image_path = args.image
    if image_path is None:
        image_path = find_default_image()
        if image_path is not None:
            print(f"ℹ️ No image path provided. Using default image: {image_path}")

    if image_path is None:
        raise FileNotFoundError(
            "❌ No input image was provided and no default image could be found. "
            "Please pass a valid image path as the first argument."
        )

    image_path = validate_file(image_path, "Input image")
    parts_model_path = validate_file(args.parts_model, "Parts model")
    damages_model_path = validate_file(args.damages_model, "Damages model")

    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unable to load image: {image_path}")

    print("🔄 Loading AccidentAI Deep Learning Models...")
    parts_model = YOLO(parts_model_path)
    damages_model = YOLO(damages_model_path)

    print("🔎 Step 1: Running Car Parts Segmentation Pipeline...")
    parts = run_segmentation(
        parts_model,
        image,
        source="parts",
        min_confidence=args.confidence,
        max_detections=args.max_det,
    )
    print(f"   -> Successfully isolated {len(parts)} structural car parts.")

    print("🔎 Step 2: Running Car Damage Segmentation Pipeline...")
    damages = run_segmentation(
        damages_model,
        image,
        source="damages",
        min_confidence=args.confidence,
        max_detections=args.max_det,
    )
    print(f"   -> Successfully isolated {len(damages)} structural damage events.")

    print("⚙️ Step 3: Computing Pixel-Level Spatial Overlaps...")
    assignments = compute_damage_assignments(parts, damages)
    
    report = format_report(assignments, parts_count=len(parts))
    print(report)

    if not args.no_visualize:
        print("🎨 Generating Visual Report Presentation...")
        visualize_results(image, parts, damages, assignments)


if __name__ == "__main__":
    main()