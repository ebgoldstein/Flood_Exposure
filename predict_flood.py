#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a flood / no_flood classifier over a manifest CSV."
    )
    parser.add_argument("--input", required=True, help="Input CSV with an image_path column.")
    parser.add_argument("--output", required=True, help="Output CSV path.")
    parser.add_argument(
        "--model",
        required=True,
        help="Path to a flood model (.tflite, .keras, or .h5).",
    )
    parser.add_argument(
        "--model-format",
        choices=("auto", "tflite", "keras"),
        default="auto",
        help="Model format. Defaults to auto-detection from the file extension.",
    )
    parser.add_argument(
        "--class-names",
        default="flooded,not_flooded",
        help="Comma-separated class names in output order.",
    )
    parser.add_argument(
        "--pixel-scale",
        type=float,
        default=255.0,
        help="Divide RGB pixel values by this amount before inference.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=500,
        help="Print progress every N rows.",
    )
    return parser.parse_args()


def get_base_runtime():
    missing = []
    try:
        import numpy as np
    except ImportError:
        missing.append("numpy")
        np = None

    try:
        import pandas as pd
    except ImportError:
        missing.append("pandas")
        pd = None

    try:
        from PIL import Image
    except ImportError:
        missing.append("Pillow")
        Image = None

    if missing:
        raise SystemExit(
            "Missing Python packages: "
            + ", ".join(missing)
            + ". Install them before running flood inference."
        )

    Image.MAX_IMAGE_PIXELS = None
    return pd, np, Image


def get_tflite_interpreter_cls():
    try:
        from tflite_runtime.interpreter import Interpreter
    except ImportError:
        try:
            import tensorflow as tf
        except ImportError as exc:
            raise SystemExit(
                "Missing Python package for TFLite inference: install `tflite-runtime` or `tensorflow`."
            ) from exc
        Interpreter = tf.lite.Interpreter
    return Interpreter


def get_tensorflow_module():
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise SystemExit(
            "Missing Python package for Keras inference: install `tensorflow`."
        ) from exc
    return tf


def parse_label_list(value: str) -> list[str]:
    labels = [item.strip() for item in value.split(",") if item.strip()]
    if not labels:
        raise SystemExit("Class names cannot be empty.")
    return labels


def normalize_name(value: str) -> str:
    return "".join(ch.lower() if ch.isalnum() else "_" for ch in value).strip("_")


def build_score_columns(labels: list[str]) -> tuple[dict[int, str], list[str]]:
    columns_by_id: dict[int, str] = {}
    ordered_columns: list[str] = []
    seen: dict[str, int] = {}
    for class_id, label in enumerate(labels):
        slug = normalize_name(label) or f"class_{class_id}"
        seen[slug] = seen.get(slug, 0) + 1
        if seen[slug] > 1:
            slug = f"{slug}_{seen[slug]}"
        column_name = f"flood_score_{slug}"
        columns_by_id[class_id] = column_name
        ordered_columns.append(column_name)
    return columns_by_id, ordered_columns


def detect_model_format(model_path: Path, requested: str) -> str:
    if requested != "auto":
        return requested
    suffix = model_path.suffix.lower()
    if suffix == ".tflite":
        return "tflite"
    if suffix in {".keras", ".h5", ".hdf5"}:
        return "keras"
    raise SystemExit(
        f"Could not detect model format for {model_path}. "
        "Use --model-format tflite or --model-format keras."
    )


def quantize_array(array, dtype, quantization, np_module):
    if dtype == np_module.float32:
        return array.astype(np_module.float32)

    scale, zero_point = quantization
    if not scale:
        return array.astype(dtype)

    quantized = np_module.rint(array / scale + zero_point)
    info = np_module.iinfo(dtype)
    quantized = np_module.clip(quantized, info.min, info.max)
    return quantized.astype(dtype)


def dequantize_array(array, quantization, np_module):
    scale, zero_point = quantization
    output = array.astype(np_module.float32)
    if not scale:
        return output
    return (output - zero_point) * scale


def normalize_probabilities(scores, np_module) -> list[float]:
    output = np_module.asarray(scores, dtype=np_module.float32).reshape(-1)
    if output.size == 0:
        raise ValueError("empty model output")
    if not np_module.isfinite(output).all():
        raise ValueError("non-finite model output")

    if np_module.all(output >= 0):
        total = float(output.sum())
        if total > 0:
            return (output / total).astype(np_module.float32).tolist()

    shifted = output - float(output.max())
    exp_scores = np_module.exp(shifted)
    total = float(exp_scores.sum())
    if total <= 0:
        raise ValueError("invalid model output normalization")
    return (exp_scores / total).astype(np_module.float32).tolist()


def load_image(image_path: str, image_cls, np_module):
    with image_cls.open(image_path) as image:
        return np_module.asarray(image.convert("RGB"))


def build_prediction_row(
    probabilities_like,
    labels: list[str],
    score_columns_by_id: dict[int, str],
    np_module,
) -> dict[str, object]:
    probabilities = normalize_probabilities(probabilities_like, np_module=np_module)
    if len(probabilities) != len(labels):
        raise ValueError(
            f"Output length mismatch: expected {len(labels)} scores, got {len(probabilities)}."
        )
    predicted_class_id = int(
        max(range(len(probabilities)), key=lambda class_id: probabilities[class_id])
    )
    sorted_probabilities = sorted(probabilities, reverse=True)
    margin = (
        sorted_probabilities[0] - sorted_probabilities[1]
        if len(sorted_probabilities) >= 2
        else sorted_probabilities[0]
    )

    result: dict[str, object] = {
        "flood_status": "ok",
        "flood_error": "",
        "flood_class_id": predicted_class_id,
        "flood_label": labels[predicted_class_id],
        "flood_confidence": probabilities[predicted_class_id],
        "flood_margin": margin,
    }
    for class_id, column_name in score_columns_by_id.items():
        result[column_name] = probabilities[class_id]
    return result


class TFLiteFloodClassifier:
    def __init__(self, model_path: Path, labels: list[str], np_module, image_cls, pixel_scale: float):
        self.labels = labels
        self.np = np_module
        self.image_cls = image_cls
        self.pixel_scale = pixel_scale
        interpreter_cls = get_tflite_interpreter_cls()
        self.interpreter = interpreter_cls(model_path=str(model_path.resolve()))
        self.interpreter.allocate_tensors()

        self.input_details = self.interpreter.get_input_details()[0]
        self.output_details = self.interpreter.get_output_details()[0]
        input_shape = [int(value) for value in self.input_details["shape"]]
        output_shape = [int(value) for value in self.output_details["shape"]]

        if len(input_shape) != 4:
            raise SystemExit(f"Unsupported TFLite input shape: {input_shape}")
        if input_shape[-1] == 3:
            self.channel_first = False
            self.input_height = input_shape[1]
            self.input_width = input_shape[2]
        elif input_shape[1] == 3:
            self.channel_first = True
            self.input_height = input_shape[2]
            self.input_width = input_shape[3]
        else:
            raise SystemExit(f"Unsupported TFLite channel layout: {input_shape}")

        self.input_dtype = self.input_details["dtype"]
        self.input_quantization = self.input_details.get("quantization", (0.0, 0))
        self.output_quantization = self.output_details.get("quantization", (0.0, 0))
        self.input_index = int(self.input_details["index"])
        self.output_index = int(self.output_details["index"])
        self.output_count = output_shape[-1]

        if len(self.labels) != self.output_count:
            raise SystemExit(
                f"Class-name mismatch: model outputs {self.output_count} scores, "
                f"but {len(self.labels)} labels were provided."
            )

        try:
            self.resample = self.image_cls.Resampling.BILINEAR
        except AttributeError:
            self.resample = self.image_cls.BILINEAR

    def predict(self, image_array):
        resized = self.image_cls.fromarray(
            image_array.astype(self.np.uint8, copy=False)
        ).resize((self.input_width, self.input_height), resample=self.resample)
        tensor = self.np.asarray(resized, dtype=self.np.float32)
        if self.pixel_scale != 1.0:
            tensor = tensor / self.pixel_scale
        if self.channel_first:
            tensor = self.np.transpose(tensor, (2, 0, 1))
        tensor = self.np.expand_dims(tensor, axis=0)
        tensor = quantize_array(
            tensor,
            dtype=self.input_dtype,
            quantization=self.input_quantization,
            np_module=self.np,
        )
        self.interpreter.set_tensor(self.input_index, tensor)
        self.interpreter.invoke()
        raw_output = self.interpreter.get_tensor(self.output_index)
        return dequantize_array(raw_output, self.output_quantization, self.np)


class KerasFloodClassifier:
    def __init__(self, model_path: Path, labels: list[str], np_module, image_cls, pixel_scale: float):
        self.labels = labels
        self.np = np_module
        self.image_cls = image_cls
        self.pixel_scale = pixel_scale
        tf_module = get_tensorflow_module()
        self.model = tf_module.keras.models.load_model(model_path.resolve())

        input_shape = [value if value is not None else -1 for value in self.model.input_shape]
        output_shape = [value if value is not None else -1 for value in self.model.output_shape]

        if len(input_shape) != 4:
            raise SystemExit(f"Unsupported Keras input shape: {input_shape}")
        if input_shape[-1] == 3:
            self.channel_first = False
            self.input_height = int(input_shape[1])
            self.input_width = int(input_shape[2])
        elif input_shape[1] == 3:
            self.channel_first = True
            self.input_height = int(input_shape[2])
            self.input_width = int(input_shape[3])
        else:
            raise SystemExit(f"Unsupported Keras channel layout: {input_shape}")

        self.output_count = int(output_shape[-1])
        if len(self.labels) != self.output_count:
            raise SystemExit(
                f"Class-name mismatch: model outputs {self.output_count} scores, "
                f"but {len(self.labels)} labels were provided."
            )

        try:
            self.resample = self.image_cls.Resampling.BILINEAR
        except AttributeError:
            self.resample = self.image_cls.BILINEAR

    def predict(self, image_array):
        resized = self.image_cls.fromarray(
            image_array.astype(self.np.uint8, copy=False)
        ).resize((self.input_width, self.input_height), resample=self.resample)
        tensor = self.np.asarray(resized, dtype=self.np.float32)
        if self.pixel_scale != 1.0:
            tensor = tensor / self.pixel_scale
        if self.channel_first:
            tensor = self.np.transpose(tensor, (2, 0, 1))
        tensor = self.np.expand_dims(tensor, axis=0)
        return self.model.predict(tensor, verbose=0)


def main() -> int:
    args = parse_args()
    if args.pixel_scale <= 0:
        raise SystemExit("--pixel-scale must be greater than 0.")

    pd, np_module, image_cls = get_base_runtime()
    input_path = Path(args.input).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    model_path = Path(args.model).expanduser().resolve()
    labels = parse_label_list(args.class_names)
    score_columns_by_id, score_columns = build_score_columns(labels)
    model_format = detect_model_format(model_path, args.model_format)

    df = pd.read_csv(input_path)
    if "image_path" not in df.columns:
        raise SystemExit(f"{input_path} is missing an image_path column.")

    if model_format == "tflite":
        classifier = TFLiteFloodClassifier(
            model_path=model_path,
            labels=labels,
            np_module=np_module,
            image_cls=image_cls,
            pixel_scale=args.pixel_scale,
        )
    else:
        classifier = KerasFloodClassifier(
            model_path=model_path,
            labels=labels,
            np_module=np_module,
            image_cls=image_cls,
            pixel_scale=args.pixel_scale,
        )

    results: list[dict[str, object]] = []
    for index, row in df.iterrows():
        result: dict[str, object] = {
            "flood_status": "ok",
            "flood_error": "",
            "flood_class_id": "",
            "flood_label": "",
            "flood_confidence": "",
            "flood_margin": "",
        }
        for column_name in score_columns:
            result[column_name] = ""

        try:
            image = load_image(str(row["image_path"]), image_cls, np_module)
        except Exception as exc:
            result["flood_status"] = "load_error"
            result["flood_error"] = f"{type(exc).__name__}: {exc}"
            results.append(result)
            continue

        try:
            raw_output = classifier.predict(image)
            result = build_prediction_row(
                probabilities_like=raw_output,
                labels=labels,
                score_columns_by_id=score_columns_by_id,
                np_module=np_module,
            )
        except Exception as exc:
            result["flood_status"] = "predict_error"
            result["flood_error"] = f"{type(exc).__name__}: {exc}"

        results.append(result)
        if (index + 1) % args.progress_every == 0:
            print(f"processed_rows={index + 1}")

    result_df = pd.DataFrame(results)
    merged_df = pd.concat([df.reset_index(drop=True), result_df], axis=1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged_df.to_csv(output_path, index=False)

    print(f"input_csv={input_path}")
    print(f"model={model_path}")
    print(f"output_csv={output_path}")
    print(f"rows_written={len(merged_df)}")
    print(f"ok_rows={(merged_df['flood_status'] == 'ok').sum()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
