#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render flooded images with YOLO boxes and a flood score overlay."
    )
    parser.add_argument("--input", required=True, help="Counts CSV from predict_yolo.py.")
    parser.add_argument(
        "--detections",
        required=True,
        help="Detections CSV from predict_yolo.py.",
    )
    parser.add_argument("--output-dir", required=True, help="Directory for rendered JPEGs.")
    parser.add_argument(
        "--classes",
        default="",
        help="Optional comma-separated class names to draw. Defaults to all detections in the CSV.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=0,
        help="Optional maximum number of images to render.",
    )
    parser.add_argument(
        "--min-flood-score",
        type=float,
        default=0.5,
        help="Only render images at or above this flood score when flood columns are available.",
    )
    parser.add_argument(
        "--all-images",
        action="store_true",
        help="Render all rows instead of only flooded rows.",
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
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        missing.append("Pillow")
        Image = None
        ImageDraw = None
        ImageFont = None

    if missing:
        raise SystemExit(
            "Missing Python packages: "
            + ", ".join(missing)
            + ". Install them before rendering annotations."
        )

    Image.MAX_IMAGE_PIXELS = None
    return pd, Image, ImageDraw, ImageFont


def parse_float(value) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def normalize_name(value: str) -> str:
    return "".join(ch.lower() if ch.isalnum() else "_" for ch in value).strip("_")


def should_draw_class(class_name: str, allowed_classes: set[str]) -> bool:
    if not allowed_classes:
        return True
    return normalize_name(class_name) in allowed_classes


def pick_flood_score(row) -> float | None:
    for column_name in ("flood_score_flooded", "flood_confidence"):
        if column_name in row.index:
            score = parse_float(row.get(column_name))
            if score is not None:
                return score
    return None


def is_flood_row(row, min_flood_score: float) -> bool:
    flood_label = str(row.get("flood_label", "") or "").strip().lower()
    flood_score = pick_flood_score(row)
    if flood_label:
        if flood_label != "flooded":
            return False
        if flood_score is not None and flood_score < min_flood_score:
            return False
        return True
    if flood_score is None:
        return True
    return flood_score >= min_flood_score


def load_font(image_font_cls, size: int):
    for font_name in (
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "DejaVuSans.ttf",
    ):
        try:
            return image_font_cls.truetype(font_name, size)
        except Exception:
            continue
    return image_font_cls.load_default()


def draw_detections(
    image_path: Path,
    detections,
    flood_score: float | None,
    output_path: Path,
    image_cls,
    image_draw_cls,
    image_font_cls,
) -> None:
    with image_cls.open(image_path) as image:
        annotated = image.convert("RGB")
        draw = image_draw_cls.Draw(annotated)
        width, height = annotated.size
        line_width = max(2, min(width, height) // 300)
        label_font = load_font(image_font_cls, max(12, min(width, height) // 140))
        overlay_font = load_font(image_font_cls, max(24, min(width, height) // 18))

        for _, detection in detections.iterrows():
            class_name = str(detection.get("class_name", "") or "")
            confidence = parse_float(detection.get("confidence")) or 0.0
            x1 = parse_float(detection.get("x1")) or 0.0
            y1 = parse_float(detection.get("y1")) or 0.0
            x2 = parse_float(detection.get("x2")) or 0.0
            y2 = parse_float(detection.get("y2")) or 0.0
            label = f"{class_name} {confidence:.2f}"

            draw.rectangle((x1, y1, x2, y2), outline="#d97706", width=line_width)
            left, top, right, bottom = draw.textbbox((x1, y1), label, font=label_font)
            label_height = bottom - top
            label_box = (x1, max(0, y1 - label_height - 6), x1 + (right - left) + 8, y1)
            draw.rectangle(label_box, fill="#d97706")
            draw.text((label_box[0] + 4, label_box[1] + 2), label, fill="white", font=label_font)

        if flood_score is not None:
            overlay_label = f"Flood {flood_score:.3f}"
            left, top, right, bottom = draw.textbbox((0, 0), overlay_label, font=overlay_font)
            margin = max(18, min(width, height) // 30)
            text_width = right - left
            text_height = bottom - top
            box_right = width - margin
            box_left = max(0, box_right - text_width - margin)
            box_top = margin
            box_bottom = box_top + text_height + margin
            draw.rectangle((box_left, box_top, box_right, box_bottom), fill="black")
            draw.text(
                (box_right - text_width - margin // 2, box_top + margin // 2),
                overlay_label,
                fill="white",
                font=overlay_font,
            )

        annotated.save(output_path, format="JPEG", quality=90)


def main() -> int:
    args = parse_args()
    pd, image_cls, image_draw_cls, image_font_cls = get_runtime_modules()

    input_path = Path(args.input).expanduser().resolve()
    detections_path = Path(args.detections).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    counts_df = pd.read_csv(input_path)
    detections_df = pd.read_csv(detections_path)

    if "image_path" not in counts_df.columns:
        raise SystemExit(f"{input_path} is missing an image_path column.")
    if "image_path" not in detections_df.columns:
        raise SystemExit(f"{detections_path} is missing an image_path column.")

    allowed_classes = {
        normalize_name(item) for item in args.classes.split(",") if item.strip()
    }
    if allowed_classes:
        detections_df = detections_df[
            detections_df["class_name"].astype(str).map(lambda value: should_draw_class(value, allowed_classes))
        ]

    rows_to_render = counts_df if args.all_images else counts_df[counts_df.apply(
        lambda row: is_flood_row(row, args.min_flood_score), axis=1
    )]
    if args.max_images:
        rows_to_render = rows_to_render.head(args.max_images)

    rendered_rows: list[dict[str, object]] = []
    for rank, (_, row) in enumerate(rows_to_render.iterrows(), start=1):
        image_path = Path(str(row["image_path"])).expanduser()
        detections = detections_df[detections_df["image_path"].astype(str) == str(row["image_path"])]
        name = Path(str(row["image_path"])).name
        if not Path(name).suffix:
            name = f"{name}.jpg"
        annotated_name = f"{rank:06d}__{name}"
        annotated_path = output_dir / annotated_name

        status = "ok"
        error = ""
        flood_score = pick_flood_score(row)
        try:
            draw_detections(
                image_path=image_path,
                detections=detections,
                flood_score=flood_score,
                output_path=annotated_path,
                image_cls=image_cls,
                image_draw_cls=image_draw_cls,
                image_font_cls=image_font_cls,
            )
        except Exception as exc:
            status = "error"
            error = f"{type(exc).__name__}: {exc}"

        rendered_row = row.to_dict()
        rendered_row["annotated_image"] = str(annotated_path) if status == "ok" else ""
        rendered_row["annotation_status"] = status
        rendered_row["annotation_error"] = error
        rendered_row["detections_drawn"] = int(len(detections))
        rendered_row["flood_score_drawn"] = flood_score if flood_score is not None else ""
        rendered_rows.append(rendered_row)

    rendered_rows_path = output_dir / "rendered_rows.csv"
    pd.DataFrame(rendered_rows).to_csv(rendered_rows_path, index=False)

    print(f"input_csv={input_path}")
    print(f"detections_csv={detections_path}")
    print(f"output_dir={output_dir}")
    print(f"rendered_rows_csv={rendered_rows_path}")
    print(f"images_rendered={len(rendered_rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
