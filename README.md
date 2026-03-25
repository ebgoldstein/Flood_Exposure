# Minimal Exposure Pipeline

This folder contains a small, standalone version of the workflow:

1. build a manifest from an image archive
2. run flood / no-flood predictions
3. run YOLO detections and count the classes you care about
4. render flooded images with YOLO boxes and a flood score overlay

The scripts are intentionally simple. They read a CSV with `image_path`, add new columns, and write a new CSV.

## Files

- `build_manifest.py`: walks an image directory and writes a CSV manifest with paths, timestamps, camera info, and image metadata
- `predict_flood.py`: runs a flood classifier over the manifest and appends flood columns
- `predict_yolo.py`: runs YOLO over the images and appends per-class count columns, with an optional detections CSV
- `render_flood_yolo.py`: renders flooded images with YOLO boxes and the flood score in the upper right

## Dependencies

Install the common dependencies:

```bash
pip install pandas pillow numpy ultralytics
```

For flood inference, install one of:

```bash
pip install tensorflow
```

or

```bash
pip install tflite-runtime
```

## Example

Build a manifest from the mounted archive:

```bash
python3 minimal/build_manifest.py \
  --root "/Volumes/Exposure/Archives" \
  --output minimal/outputs/archive_manifest.csv
```

Run the flood classifier:

```bash
python3 minimal/predict_flood.py \
  --input minimal/outputs/archive_manifest.csv \
  --output minimal/outputs/archive_manifest_flood.csv \
  --model /absolute/path/to/flood_model.tflite
```

Run YOLO26 and keep only the classes you care about:

```bash
python3 minimal/predict_yolo.py \
  --input minimal/outputs/archive_manifest_flood.csv \
  --output minimal/outputs/archive_manifest_flood_yolo.csv \
  --detections-output minimal/outputs/archive_manifest_flood_yolo_detections.csv \
  --weights yolo26m.pt \
  --classes "person,bicycle,car,motorcycle,truck,boat"
```

Render flooded images with boxes and flood scores:

```bash
python3 minimal/render_flood_yolo.py \
  --input minimal/outputs/archive_manifest_flood_yolo.csv \
  --detections minimal/outputs/archive_manifest_flood_yolo_detections.csv \
  --output-dir minimal/outputs/rendered \
  --classes "person,car,truck,bicycle"
```

## Output columns

`build_manifest.py` writes a base table including:

- `image_path`
- `camera_name`
- `timestamp`
- `datetime`
- `year`, `month`, `day`, `time`
- `camera_make`, `camera_model`
- `width`, `height`

`predict_flood.py` appends:

- `flood_status`, `flood_error`
- `flood_class_id`, `flood_label`, `flood_confidence`, `flood_margin`
- one `flood_score_*` column per class

`predict_yolo.py` appends:

- `yolo_status`, `yolo_error`
- `total_detections`
- `present_classes`
- `class_counts_json`
- one `count_*` column per selected class

The detections CSV contains:

- `image_path`
- `class_id`, `class_name`, `confidence`
- `x1`, `y1`, `x2`, `y2`

## Notes

- `build_manifest.py` works on `/Volumes/Exposure`, but using `/Volumes/Exposure/Archives` is usually cleaner.
- The manifest script skips hidden/system folders such as `.Trashes`, `.Spotlight-V100`, `$RECYCLE.BIN`, and `System Volume Information`.
- The scripts are meant to be easy to read and modify, not a full production pipeline.
