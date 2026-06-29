import argparse
from pathlib import Path
from typing import Any

import yaml
from ultralytics import YOLO


def create_data_yaml(data_dir: Path, names: list[str], output_path: Path) -> Path:
    data_config = {
        "path": str(data_dir.resolve()),
        "train": str((data_dir / "train").resolve()),
        "val": str((data_dir / "val").resolve()),
        "nc": len(names),
        "names": names,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data_config, f, sort_keys=False)

    print(f"✅ Created data YAML at: {output_path}")
    return output_path


def validate_dataset_labels(data_dir: Path, nc: int) -> None:
    invalid = []
    found_classes = set()

    for subset in ["train", "val"]:
        labels_dir = data_dir / subset / "labels"

        if not labels_dir.exists():
            continue

        for label_file in sorted(labels_dir.glob("*.txt")):
            content = label_file.read_text(encoding="utf-8").strip()

            if not content:
                continue

            for line_num, line in enumerate(content.splitlines(), 1):
                parts = line.strip().split()

                if len(parts) < 5:
                    invalid.append(
                        (label_file, line_num, "too few values", line)
                    )
                    continue

                try:
                    class_id = int(parts[0])
                except ValueError:
                    invalid.append(
                        (label_file, line_num, "invalid class id", line)
                    )
                    continue

                found_classes.add(class_id)

                if class_id < 0 or class_id >= nc:
                    invalid.append(
                        (
                            label_file,
                            line_num,
                            f"class id {class_id} outside [0, {nc - 1}]",
                            line,
                        )
                    )

    if invalid:
        summary = [
            f"{p.relative_to(data_dir)}:{ln} {msg}"
            for p, ln, msg, _ in invalid[:20]
        ]

        details = "\n".join(summary)

        raise ValueError(
            f"❌ Found {len(invalid)} invalid label entries.\n"
            f"Expected class ids in [0, {nc - 1}], "
            f"but dataset contains: {sorted(found_classes)}.\n\n"
            f"First invalid entries:\n{details}"
        )


def train_model(
    base_model: str,
    data_yaml: str,
    epochs: int,
    imgsz: int,
    device: str,
    project: str,
    name: str,
    batch: int,
    workers: int,
):
    model = YOLO(base_model)

    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        device=device,
        project=project,
        name=name,
        batch=batch,
        workers=workers,
        cache=True,
        amp=False,
        save=True,
        exist_ok=True,
        patience=10
    )

    output_dir = Path(project) / name
    return output_dir, results


def validate_trained_model(
    weight_path: Path,
    data_yaml: str,
    imgsz: int,
    device: str
):
    print(f"\n🔎 Validating model: {weight_path}")

    validator = YOLO(str(weight_path))

    metrics = validator.val(
        data=data_yaml,
        imgsz=imgsz,
        device=device
    )

    return metrics


def print_metrics(metrics: Any):
    print("\n" + "=" * 50)
    print("📊 FINAL MODEL PERFORMANCE")
    print("=" * 50)

    if hasattr(metrics, "box") and metrics.box is not None:
        print(f"mAP50:     {metrics.box.map50 * 100:.2f}%")
        print(f"mAP50-95:  {metrics.box.map * 100:.2f}%")

    print("=" * 50 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Train YOLOv8 vehicle parts model"
    )

    parser.add_argument(
        "--parts-dataset",
        type=str,
        required=True,
        help="Dataset path"
    )

    parser.add_argument(
        "--parts-names",
        type=str,
        required=True,
        help="Comma-separated class names"
    )

    parser.add_argument(
        "--base-model",
        type=str,
        default="yolov8n.pt",
        help="Base YOLO model"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=40
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=640
    )

    parser.add_argument(
        "--device",
        type=str,
        default="0"
    )

    parser.add_argument(
        "--project",
        type=str,
        default="runs/detect"
    )

    parser.add_argument(
        "--batch",
        type=int,
        default=8
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=2
    )

    args = parser.parse_args()

    dataset_dir = Path(args.parts_dataset)

    if not dataset_dir.exists():
        raise FileNotFoundError(
            f"❌ Dataset not found: {dataset_dir}"
        )

    class_names = [
        n.strip()
        for n in args.parts_names.split(",")
        if n.strip()
    ]

    if not class_names:
        raise ValueError("❌ No class names provided")

    validate_dataset_labels(
        dataset_dir,
        len(class_names)
    )

    yaml_path = dataset_dir / "data_parts.yaml"

    create_data_yaml(
        dataset_dir,
        class_names,
        yaml_path
    )

    output_dir, _ = train_model(
        base_model=args.base_model,
        data_yaml=str(yaml_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        device=args.device,
        project=args.project,
        name="vehicle_parts_model",
        batch=args.batch,
        workers=args.workers,
    )

    weights_dir = output_dir / "weights"

    best_weights = (
        weights_dir / "best.pt"
        if (weights_dir / "best.pt").exists()
        else weights_dir / "last.pt"
    )

    if best_weights.exists():
        metrics = validate_trained_model(
            best_weights,
            str(yaml_path),
            args.imgsz,
            args.device
        )

        print_metrics(metrics)

    print("🏁 TRAINING COMPLETED")


if __name__ == "__main__":
    main()