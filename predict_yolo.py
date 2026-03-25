#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run YOLO detection over a manifest CSV and write per-image class counts."
    )
    parser.add_argument("--input", required=True, help="Input CSV with an image_path column.")
    parser.add_argument("--output", required=True, help="Output counts CSV path.")
    parser.add_argument(
        "--detections-output",
        default="",
        help="Optional detections CSV path with one row per box.",
    )
    parser.add_argument(
        "--weights",
        required=True,
        help="YOLO weights path or model alias, for example yolo26m.pt.",
    )
    parser.add_argument(
        "--classes",
        default="",
        help="Optional comma-separated class names or ids to keep. Defaults to all classes in the model.",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--device", default="")
    parser.add_argument(
        "--progress-every",
        type=int,
        default=500,
        help="Print progress every N rows.",
    )
    return parser.parse_args()


def get_runtime_modules():
    missing = []
    try:
        import pandas as pd
    except ImportError:
        missing.append("pandas")
        pd = None

    try:
        from ultralytics import YOLO
    except ImportError:
        missing.append("ultralytics")
        YOLO = None

    if missing:
        raise SystemExit(
            "Missing Python packages: "
            + ", ".join(missing)
            + ". Install them before running YOLO inference."
        )

    return pd, YOLO


def normalize_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def resolve_model_names(model) -> dict[int, str]:
    raw_names = model.names
    if isinstance(raw_names, dict):
        return {int(key): str(value) for key, value in raw_names.items()}
    return {index: str(value) for index, value in enumerate(raw_names)}


def resolve_selected_classes(names_by_id: dict[int, str], classes_arg: str) -> list[int]:
    tokens = [item.strip() for item in classes_arg.split(",") if item.strip()]
    if not tokens:
        return sorted(names_by_id)

    normalized_lookup = {
        normalize_name(name): class_id for class_id, name in names_by_id.items()
    }
    selected: list[int] = []
    for token in tokens:
        if token.isdigit():
            class_id = int(token)
            if class_id not in names_by_id:
                raise SystemExit(f"Unknown class id: {class_id}")
            selected.append(class_id)
            continue

        normalized_token = normalize_name(token)
        if normalized_token not in normalized_lookup:
            known = ", ".join(f"{idx}:{name}" for idx, name in sorted(names_by_id.items()))
            raise SystemExit(f"Unknown class name: {token}. Available classes: {known}")
        selected.append(normalized_lookup[normalized_token])

    return sorted(set(selected))


def build_count_columns(
    selected_class_ids: list[int], names_by_id: dict[int, str]
) -> tuple[dict[int, str], list[str]]:
    slug_counts: Counter[str] = Counter()
    columns_by_id: dict[int, str] = {}
    ordered_columns: list[str] = []

    for class_id in selected_class_ids:
        base_slug = normalize_name(names_by_id[class_id]) or f"class_{class_id}"
        slug_counts[base_slug] += 1
        slug = (
            base_slug
            if slug_counts[base_slug] == 1
            else f"{base_slug}_{slug_counts[base_slug]}"
        )
        column_name = f"count_{slug}"
        columns_by_id[class_id] = column_name
        ordered_columns.append(column_name)

    return columns_by_id, ordered_columns


def collect_counts(result, names_by_id: dict[int, str]) -> tuple[Counter[str], list[dict[str, object]]]:
    counts: Counter[str] = Counter()
    detections: list[dict[str, object]] = []
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return counts, detections

    class_ids = boxes.cls.int().tolist()
    confidences = boxes.conf.tolist()
    coordinates = boxes.xyxy.tolist()

    for class_id, confidence, xyxy in zip(class_ids, confidences, coordinates):
        class_id = int(class_id)
        class_name = names_by_id.get(class_id, str(class_id))
        counts[class_name] += 1
        detections.append(
            {
                "class_id": class_id,
                "class_name": class_name,
                "confidence": float(confidence),
                "x1": float(xyxy[0]),
                "y1": float(xyxy[1]),
                "x2": float(xyxy[2]),
                "y2": float(xyxy[3]),
            }
        )

    return counts, detections


def build_empty_output_row(row, count_columns: list[str]) -> dict[str, object]:
    output_row = row.to_dict()
    output_row["yolo_status"] = "ok"
    output_row["yolo_error"] = ""
    output_row["total_detections"] = 0
    output_row["present_classes"] = ""
    output_row["class_counts_json"] = "{}"
    for column_name in count_columns:
        output_row[column_name] = 0
    return output_row


def predict_with_fallback(model, batch_paths: list[str], predict_kwargs: dict[str, object]):
    try:
        return model.predict(**predict_kwargs), None
    except Exception as exc:
        fallback_results = []
        fallback_errors = []
        for image_path in batch_paths:
            single_kwargs = dict(predict_kwargs)
            single_kwargs["source"] = [image_path]
            try:
                fallback_results.append(model.predict(**single_kwargs)[0])
                fallback_errors.append("")
            except Exception as single_exc:
                fallback_results.append(None)
                fallback_errors.append(f"{type(single_exc).__name__}: {single_exc}")
        return fallback_results, fallback_errors


def main() -> int:
    args = parse_args()
    pd, yolo_cls = get_runtime_modules()

    input_path = Path(args.input).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    detections_path = (
        Path(args.detections_output).expanduser().resolve() if args.detections_output else None
    )

    df = pd.read_csv(input_path)
    if "image_path" not in df.columns:
        raise SystemExit(f"{input_path} is missing an image_path column.")

    model = yolo_cls(args.weights)
    names_by_id = resolve_model_names(model)
    selected_class_ids = resolve_selected_classes(names_by_id, args.classes)
    class_columns_by_id, count_columns = build_count_columns(selected_class_ids, names_by_id)

    counts_rows: list[dict[str, object]] = []
    detection_rows: list[dict[str, object]] = []
    image_paths = [str(path) for path in df["image_path"].tolist()]

    for batch_start in range(0, len(image_paths), args.batch_size):
        batch_df = df.iloc[batch_start : batch_start + args.batch_size]
        batch_paths = batch_df["image_path"].astype(str).tolist()

        predict_kwargs = {
            "source": batch_paths,
            "conf": args.conf,
            "iou": args.iou,
            "imgsz": args.imgsz,
            "max_det": args.max_det,
            "verbose": False,
            "save": False,
        }
        if selected_class_ids:
            predict_kwargs["classes"] = selected_class_ids
        if args.device:
            predict_kwargs["device"] = args.device

        results, batch_errors = predict_with_fallback(model, batch_paths, predict_kwargs)

        for item_index, ((_, row), result) in enumerate(zip(batch_df.iterrows(), results)):
            output_row = build_empty_output_row(row, count_columns)

            if result is None:
                output_row["yolo_status"] = "predict_error"
                if batch_errors is None:
                    output_row["yolo_error"] = "Unknown predict error"
                else:
                    output_row["yolo_error"] = batch_errors[item_index]
                counts_rows.append(output_row)
                continue

            counts, detections = collect_counts(result, names_by_id)
            output_row["total_detections"] = int(sum(counts.values()))
            output_row["present_classes"] = ",".join(sorted(counts))
            output_row["class_counts_json"] = json.dumps(
                dict(sorted(counts.items())), sort_keys=True
            )
            for class_id in selected_class_ids:
                class_name = names_by_id[class_id]
                output_row[class_columns_by_id[class_id]] = int(counts.get(class_name, 0))

            counts_rows.append(output_row)
            for detection in detections:
                detection_rows.append(
                    {
                        "image_path": str(row["image_path"]),
                        **detection,
                    }
                )

        if (batch_start + len(batch_paths)) % args.progress_every == 0:
            print(f"processed_rows={batch_start + len(batch_paths)}")

    counts_df = pd.DataFrame(counts_rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    counts_df.to_csv(output_path, index=False)

    if detections_path is not None:
        detections_df = pd.DataFrame(
            detection_rows,
            columns=["image_path", "class_id", "class_name", "confidence", "x1", "y1", "x2", "y2"],
        )
        detections_path.parent.mkdir(parents=True, exist_ok=True)
        detections_df.to_csv(detections_path, index=False)

    print(f"input_csv={input_path}")
    print(f"weights={args.weights}")
    print(f"output_csv={output_path}")
    if detections_path is not None:
        print(f"detections_csv={detections_path}")
    print(f"rows_written={len(counts_df)}")
    print(
        "selected_classes="
        + ",".join(f"{class_id}:{names_by_id[class_id]}" for class_id in selected_class_ids)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
