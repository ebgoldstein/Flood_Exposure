#!/usr/bin/env python3

from __future__ import annotations

import argparse
import os
import re
from datetime import datetime
from pathlib import Path

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".tif",
    ".tiff",
    ".bmp",
    ".gif",
    ".webp",
}
SKIP_DIR_NAMES = {
    ".Spotlight-V100",
    ".Trashes",
    "$RECYCLE.BIN",
    "System Volume Information",
}
TIMESTAMP_PATTERN = re.compile(r"^(?P<camera>.+)_(?P<timestamp>\d{14})(?:\.[^.]+)?$")
DAY_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Walk an image archive and build a CSV manifest with metadata."
    )
    parser.add_argument(
        "--root",
        required=True,
        help="Directory to scan, for example /Volumes/Exposure or /Volumes/Exposure/Archives.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output CSV path.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional maximum number of images to include.",
    )
    return parser.parse_args()


def get_runtime_modules():
    missing = []
    try:
        import pandas as pd
    except ImportError:
        missing.append("pandas")
        pd = None

    pillow_modules = None
    try:
        from PIL import ExifTags, Image
    except ImportError:
        ExifTags = None
        Image = None
    else:
        Image.MAX_IMAGE_PIXELS = None
        pillow_modules = (Image, ExifTags)

    if missing:
        raise SystemExit(
            "Missing Python packages: "
            + ", ".join(missing)
            + ". Install them before building the manifest."
        )

    return pd, pillow_modules


def should_skip_dir(dirname: str) -> bool:
    return dirname.startswith(".") or dirname in SKIP_DIR_NAMES


def looks_like_image(path: Path) -> bool:
    if path.name.startswith("."):
        return False
    if path.suffix.lower() in IMAGE_EXTENSIONS:
        return True
    return bool(TIMESTAMP_PATTERN.match(path.name))


def safe_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8", errors="ignore").strip()
        except Exception:
            return ""
    return str(value).strip()


def parse_filename_bits(path: Path) -> tuple[str, datetime | None]:
    match = TIMESTAMP_PATTERN.match(path.name)
    if not match:
        return "", None
    camera_name = match.group("camera")
    timestamp = match.group("timestamp")
    try:
        return camera_name, datetime.strptime(timestamp, "%Y%m%d%H%M%S")
    except ValueError:
        return camera_name, None


def parse_day_folder(relative_parts: tuple[str, ...]) -> datetime | None:
    for part in reversed(relative_parts):
        if DAY_PATTERN.match(part):
            try:
                return datetime.strptime(part, "%Y-%m-%d")
            except ValueError:
                return None
    return None


def find_first_matching_part(relative_parts: tuple[str, ...], predicate) -> str:
    for part in relative_parts:
        if predicate(part):
            return part
    return ""


def read_image_metadata(path: Path, pillow_modules) -> dict[str, object]:
    result = {
        "width": "",
        "height": "",
        "camera_make": "",
        "camera_model": "",
        "exif_datetime_original": "",
        "metadata_error": "",
    }
    if pillow_modules is None:
        return result

    image_cls, exif_tags = pillow_modules

    try:
        with image_cls.open(path) as image:
            result["width"], result["height"] = image.size
            exif = image.getexif()
            if not exif:
                return result
            tag_map = {
                exif_tags.TAGS.get(tag_id, tag_id): safe_text(value)
                for tag_id, value in exif.items()
            }
            result["camera_make"] = safe_text(tag_map.get("Make"))
            result["camera_model"] = safe_text(tag_map.get("Model"))
            result["exif_datetime_original"] = safe_text(
                tag_map.get("DateTimeOriginal") or tag_map.get("DateTime")
            )
    except Exception as exc:
        result["metadata_error"] = f"{type(exc).__name__}: {exc}"

    return result


def parse_exif_datetime(value: str) -> datetime | None:
    if not value:
        return None
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    return None


def choose_datetime(
    exif_datetime: datetime | None,
    filename_datetime: datetime | None,
    day_datetime: datetime | None,
    file_mtime: datetime,
) -> tuple[datetime, str]:
    if exif_datetime is not None:
        return exif_datetime, "exif"
    if filename_datetime is not None:
        return filename_datetime, "filename"
    if day_datetime is not None:
        return day_datetime, "day_folder"
    return file_mtime, "file_mtime"


def iter_image_paths(root: Path):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [name for name in sorted(dirnames) if not should_skip_dir(name)]
        for filename in sorted(filenames):
            path = Path(dirpath) / filename
            if looks_like_image(path):
                yield path


def build_row(path: Path, root: Path, pillow_modules) -> dict[str, object]:
    stat = path.stat()
    file_mtime = datetime.fromtimestamp(stat.st_mtime)
    relative_path = path.relative_to(root)
    relative_parts = relative_path.parts[:-1]
    filename_camera, filename_datetime = parse_filename_bits(path)
    metadata = read_image_metadata(path, pillow_modules)
    exif_datetime = parse_exif_datetime(str(metadata["exif_datetime_original"]))
    day_datetime = parse_day_folder(relative_parts)
    chosen_datetime, datetime_source = choose_datetime(
        exif_datetime=exif_datetime,
        filename_datetime=filename_datetime,
        day_datetime=day_datetime,
        file_mtime=file_mtime,
    )

    camera_name = filename_camera or find_first_matching_part(
        relative_parts, lambda value: value.startswith("CAM_")
    )
    archive_folder = find_first_matching_part(
        relative_parts, lambda value: value.endswith(" Archive")
    )
    day_folder = find_first_matching_part(relative_parts, DAY_PATTERN.match)
    timestamp = filename_datetime.strftime("%Y%m%d%H%M%S") if filename_datetime else ""
    time_value = chosen_datetime.strftime("%H:%M:%S")
    if datetime_source == "day_folder":
        time_value = ""

    return {
        "image_path": str(path.resolve()),
        "relative_path": str(relative_path),
        "filename": path.name,
        "stem": path.stem,
        "suffix": path.suffix.lower(),
        "camera_name": camera_name,
        "camera_make": metadata["camera_make"],
        "camera_model": metadata["camera_model"],
        "timestamp": timestamp,
        "datetime": chosen_datetime.strftime("%Y-%m-%d %H:%M:%S"),
        "datetime_source": datetime_source,
        "year": chosen_datetime.year,
        "month": chosen_datetime.month,
        "day": chosen_datetime.day,
        "time": time_value,
        "archive_folder": archive_folder,
        "day_folder": day_folder,
        "width": metadata["width"],
        "height": metadata["height"],
        "file_bytes": stat.st_size,
        "file_mtime": file_mtime.strftime("%Y-%m-%d %H:%M:%S"),
        "exif_datetime_original": metadata["exif_datetime_original"],
        "metadata_error": metadata["metadata_error"],
    }


def main() -> int:
    args = parse_args()
    pd, pillow_modules = get_runtime_modules()

    root = Path(args.root).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    if not root.exists():
        raise SystemExit(f"Input directory does not exist: {root}")

    rows: list[dict[str, object]] = []
    for index, path in enumerate(iter_image_paths(root), start=1):
        rows.append(build_row(path=path, root=root, pillow_modules=pillow_modules))
        if args.limit and len(rows) >= args.limit:
            break
        if index % 1000 == 0:
            print(f"scanned_images={index}")

    if not rows:
        raise SystemExit(f"No image files found under {root}")

    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"root={root}")
    print(f"output_csv={output_path}")
    print(f"rows_written={len(df)}")
    print(f"unique_cameras={df['camera_name'].nunique(dropna=True)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
