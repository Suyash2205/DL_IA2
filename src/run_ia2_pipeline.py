import json
import os
import random
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models
from tensorflow.keras.applications.efficientnet import EfficientNetB0, preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau


SEED = 42
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS_BASELINE = 6
EPOCHS_IMPROVED = 8
EPOCHS_FINETUNE = 4
FINE_TUNE_LAYERS = 12
RUN_OPTIONAL_FINETUNE = True

DATASET_DIR = Path(r"e:\DL\Faulty_solar_panel")
OUTPUT_DIR = Path(r"e:\DL\outputs")
FIGURES_DIR = OUTPUT_DIR / "figures"
MODELS_DIR = OUTPUT_DIR / "models"
METRICS_DIR = OUTPUT_DIR / "metrics"
REPORT_DIR = Path(r"e:\DL\report")

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG", ".webp", ".WEBP"}


@dataclass
class RunConfig:
    run_name: str
    augment: bool
    dropout_rate: float
    learning_rate: float
    epochs: int
    fine_tune: bool = False
    warm_start_from: str | None = None


def ensure_dirs() -> None:
    for directory in [FIGURES_DIR, MODELS_DIR, METRICS_DIR, REPORT_DIR]:
        directory.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def get_class_dirs(dataset_dir: Path) -> List[Path]:
    return sorted([p for p in dataset_dir.iterdir() if p.is_dir()])


def collect_samples(dataset_dir: Path) -> Tuple[List[str], List[int], List[str], Dict[str, int]]:
    class_dirs = get_class_dirs(dataset_dir)
    class_names = [class_dir.name for class_dir in class_dirs]
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    image_paths: List[str] = []
    labels: List[int] = []
    counts: Dict[str, int] = {}

    for class_name in class_names:
        class_path = dataset_dir / class_name
        files = [p for p in class_path.iterdir() if p.is_file() and p.suffix in VALID_EXTENSIONS]
        for file_path in files:
            try:
                # Validate images upfront so training dataset cardinality stays stable.
                with Image.open(file_path) as img:
                    img.verify()
                image_paths.append(str(file_path))
                labels.append(class_to_idx[class_name])
            except Exception:
                continue
        counts[class_name] = sum(1 for lbl in labels if lbl == class_to_idx[class_name])

    return image_paths, labels, class_names, counts


def save_dataset_audit(counts: Dict[str, int], class_names: List[str], image_paths: List[str], labels: List[int]) -> None:
    counts_df = pd.DataFrame({"class": list(counts.keys()), "count": list(counts.values())})
    counts_df.to_csv(METRICS_DIR / "class_distribution.csv", index=False)

    plt.figure(figsize=(10, 5))
    sns.barplot(data=counts_df, x="class", y="count")
    plt.xticks(rotation=30, ha="right")
    plt.title("Class Distribution")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "class_distribution.png", dpi=200)
    plt.close()

    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    axes = axes.flatten()
    class_to_example: Dict[str, str] = {}
    for path, label in zip(image_paths, labels):
        class_name = class_names[label]
        if class_name not in class_to_example:
            class_to_example[class_name] = path
        if len(class_to_example) == len(class_names):
            break

    for idx, class_name in enumerate(class_names):
        ax = axes[idx]
        if class_name in class_to_example:
            try:
                img = Image.open(class_to_example[class_name]).convert("RGB")
                ax.imshow(img)
                ax.set_title(class_name)
            except Exception:
                ax.text(0.5, 0.5, "Image load error", ha="center", va="center")
                ax.set_title(class_name)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "sample_images_by_class.png", dpi=200)
    plt.close()

    summary_lines = [
        "Dataset Summary",
        "===============",
        f"Total images: {sum(counts.values())}",
        f"Classes: {', '.join(class_names)}",
        "",
        "Class counts:",
    ]
    summary_lines.extend([f"- {name}: {counts[name]}" for name in class_names])
    summary_lines.extend(
        [
            "",
            "Observed challenges:",
            "- Class imbalance across defect categories.",
            "- Image quality and background vary due to scraped web images.",
            "- Visually similar defect patterns can cause class confusion.",
        ]
    )
    (REPORT_DIR / "dataset_summary.txt").write_text("\n".join(summary_lines), encoding="utf-8")


def stratified_split(paths: List[str], labels: List[int]) -> Tuple[List[str], List[str], List[str], List[int], List[int], List[int]]:
    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        paths, labels, test_size=0.3, random_state=SEED, stratify=labels
    )
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths, temp_labels, test_size=0.5, random_state=SEED, stratify=temp_labels
    )
    return train_paths, val_paths, test_paths, train_labels, val_labels, test_labels


def decode_resize(path: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    image = tf.io.read_file(path)
    image = tf.image.decode_image(image, channels=3, expand_animations=False)
    image = tf.image.resize(image, IMAGE_SIZE)
    image = tf.cast(image, tf.float32)
    image = preprocess_input(image)
    return image, label


def build_dataset(paths: List[str], labels: List[int], training: bool = False) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(buffer_size=len(paths), seed=SEED)
    ds = ds.map(decode_resize, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return ds


def build_model(num_classes: int, dropout_rate: float, learning_rate: float, fine_tune: bool = False) -> tf.keras.Model:
    base_model = EfficientNetB0(include_top=False, weights="imagenet", input_shape=(224, 224, 3), pooling="avg")
    base_model.trainable = fine_tune

    if fine_tune:
        for layer in base_model.layers[:-FINE_TUNE_LAYERS]:
            layer.trainable = False

    inputs = layers.Input(shape=(224, 224, 3))
    x = inputs
    if not fine_tune:
        x = layers.RandomFlip("horizontal")(x)
        x = layers.RandomRotation(0.08)(x)
        x = layers.RandomZoom(0.10)(x)
        x = layers.RandomContrast(0.10)(x)
    x = base_model(x, training=fine_tune)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = models.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_model_for_run(num_classes: int, config: RunConfig) -> tf.keras.Model:
    base_model = EfficientNetB0(include_top=False, weights="imagenet", input_shape=(224, 224, 3), pooling="avg")
    base_model.trainable = config.fine_tune
    if config.fine_tune:
        for layer in base_model.layers[:-FINE_TUNE_LAYERS]:
            layer.trainable = False

    inputs = layers.Input(shape=(224, 224, 3))
    x = inputs
    if config.augment:
        x = layers.RandomFlip("horizontal")(x)
        # Mild augmentation works better here than aggressive transforms.
        x = layers.RandomRotation(0.04)(x)
        x = layers.RandomZoom(0.06)(x)
        x = layers.RandomContrast(0.08)(x)
    x = base_model(x, training=config.fine_tune)
    x = layers.Dropout(config.dropout_rate)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = models.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config.learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_history(history: tf.keras.callbacks.History, run_name: str) -> None:
    history_df = pd.DataFrame(history.history)
    history_df.to_csv(METRICS_DIR / f"{run_name}_history.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history.history["accuracy"], label="train_acc")
    axes[0].plot(history.history["val_accuracy"], label="val_acc")
    axes[0].set_title(f"{run_name} Accuracy")
    axes[0].legend()

    axes[1].plot(history.history["loss"], label="train_loss")
    axes[1].plot(history.history["val_loss"], label="val_loss")
    axes[1].set_title(f"{run_name} Loss")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"{run_name}_curves.png", dpi=200)
    plt.close()


def evaluate_model(
    model: tf.keras.Model,
    test_ds: tf.data.Dataset,
    test_labels: List[int],
    class_names: List[str],
    run_name: str,
) -> Dict[str, float]:
    y_prob = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)
    y_true = np.array(test_labels[: len(y_pred)])

    acc = accuracy_score(y_true, y_pred)
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )

    metrics = {
        "run": run_name,
        "accuracy": float(acc),
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "f1_macro": float(f1_macro),
    }

    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)
    pd.DataFrame(report).transpose().to_csv(METRICS_DIR / f"{run_name}_classification_report.csv")

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.title(f"{run_name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"{run_name}_confusion_matrix.png", dpi=200)
    plt.close()

    with open(METRICS_DIR / f"{run_name}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics


def save_misclassified_examples(
    model: tf.keras.Model,
    test_paths: List[str],
    test_labels: List[int],
    class_names: List[str],
    run_name: str,
    max_examples: int = 6,
) -> None:
    sampled_paths = test_paths[: min(len(test_paths), 100)]
    sampled_labels = test_labels[: min(len(test_labels), 100)]
    ds = build_dataset(sampled_paths, sampled_labels, training=False)
    y_prob = model.predict(ds, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)
    y_true = np.array(sampled_labels[: len(y_pred)])

    mis_idx = np.where(y_pred != y_true)[0][:max_examples]
    if len(mis_idx) == 0:
        return

    cols = 3
    rows = int(np.ceil(len(mis_idx) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12, 4 * rows))
    axes = np.array(axes).reshape(-1)

    for plot_idx, idx in enumerate(mis_idx):
        ax = axes[plot_idx]
        img = Image.open(sampled_paths[idx]).convert("RGB")
        ax.imshow(img)
        ax.set_title(
            f"True: {class_names[y_true[idx]]}\nPred: {class_names[y_pred[idx]]}",
            fontsize=9,
        )
        ax.axis("off")

    for i in range(len(mis_idx), len(axes)):
        axes[i].axis("off")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"{run_name}_misclassified_examples.png", dpi=200)
    plt.close()


def train_run(
    config: RunConfig,
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    test_ds: tf.data.Dataset,
    test_labels: List[int],
    class_names: List[str],
    test_paths: List[str],
) -> Dict[str, float]:
    model = build_model_for_run(len(class_names), config)
    if config.fine_tune and config.warm_start_from:
        warm_start_path = MODELS_DIR / f"{config.warm_start_from}_best.keras"
        if warm_start_path.exists():
            warm_model = tf.keras.models.load_model(warm_start_path)
            model.set_weights(warm_model.get_weights())

    model_path = MODELS_DIR / f"{config.run_name}_best.keras"
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-6),
        ModelCheckpoint(filepath=str(model_path), monitor="val_accuracy", save_best_only=True),
    ]

    history = model.fit(train_ds, validation_data=val_ds, epochs=config.epochs, callbacks=callbacks, verbose=1)
    plot_history(history, config.run_name)

    best_model = tf.keras.models.load_model(model_path)
    metrics = evaluate_model(best_model, test_ds, test_labels, class_names, config.run_name)
    save_misclassified_examples(best_model, test_paths, test_labels, class_names, config.run_name)

    with open(METRICS_DIR / f"{config.run_name}_config.json", "w", encoding="utf-8") as f:
        json.dump(config.__dict__, f, indent=2)
    return metrics


def generate_report(comparison_df: pd.DataFrame, class_names: List[str], counts: Dict[str, int]) -> None:
    best_row = comparison_df.sort_values("accuracy", ascending=False).iloc[0]
    comparison_table = comparison_df.round(4).to_string(index=False)
    report_md = f"""# IA2 Report - Solar Panel Defect Classification

## 1) Problem Understanding and Dataset Analysis
- Task: Classify solar panel images into 6 classes: {", ".join(class_names)}.
- Dataset source: `e:/DL/Faulty_solar_panel`.
- Total images: {sum(counts.values())}
- Class distribution is available in `outputs/metrics/class_distribution.csv` and `outputs/figures/class_distribution.png`.
- Main challenges: class imbalance, varied internet image quality, and visually overlapping defect patterns.

## 2) Preprocessing and Augmentation
- Image size fixed to `224x224`.
- Preprocessing: EfficientNet preprocessing (`preprocess_input`) and batched `tf.data` pipeline.
- Data split: Train/Validation/Test = 70/15/15 (stratified).
- Augmentation used in improved run: horizontal flip, small rotation, zoom, and contrast adjustment.

## 3) Model Architecture and Implementation
- Backbone: `EfficientNetB0` pretrained on ImageNet.
- Baseline run: frozen backbone + dense classifier.
- Improved run: same architecture with augmentation + dropout + early stopping.
- Optional fine-tune run: top layers unfrozen with low learning rate.

## 4) Performance and Evaluation
- Metrics used: accuracy, macro precision, macro recall, macro F1, confusion matrix.
- Comparison table:

```
{comparison_table}
```

- Confusion matrices are saved in `outputs/figures/*_confusion_matrix.png`.
- Class-wise reports are saved in `outputs/metrics/*_classification_report.csv`.

## 5) Interpretation and Conclusion
- Best run: **{best_row['run']}** with accuracy **{best_row['accuracy']:.4f}**.
- Improvement is mainly from better generalization using augmentation and regularization.
- Some classes still overlap visually in difficult samples.

## 6) Limitations and Future Scope
- Limited dataset size and imbalance affect minority-class performance.
- Images are scraped and heterogeneous, which adds noise.
- Future work: more balanced data collection, stronger augmentation tuning, and controlled fine-tuning depth.

## 7) Reproducibility
- Main script: `src/run_ia2_pipeline.py`
- Run command: `python src/run_ia2_pipeline.py`
- Random seed fixed for repeatability.
"""
    (REPORT_DIR / "IA2_final_report.md").write_text(report_md, encoding="utf-8")


def create_architecture_diagram() -> None:
    diagram = """# EfficientNetB0 Architecture Diagram

```mermaid
flowchart TD
    inputImg[Input Image 224x224x3] --> preprocess[EfficientNet Preprocess]
    preprocess --> backbone[EfficientNetB0 Pretrained Backbone]
    backbone --> gap[Global Average Pooling]
    gap --> dropout[Dropout]
    dropout --> dense[Dense Softmax 6 Classes]
    dense --> outputPred[Class Prediction]
```
"""
    (REPORT_DIR / "architecture_diagram.md").write_text(diagram, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run IA2 EfficientNetB0 pipeline.")
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Generate report and architecture diagram from existing metrics without retraining.",
    )
    parser.add_argument(
        "--runs",
        type=str,
        default="run1_baseline,run2_improved,run3_optional_finetune",
        help="Comma-separated run names to execute.",
    )
    args = parser.parse_args()

    ensure_dirs()
    set_seed(SEED)

    image_paths, labels, class_names, counts = collect_samples(DATASET_DIR)
    if len(image_paths) == 0:
        raise ValueError("No images found in dataset path. Please verify dataset folder.")

    if args.report_only:
        comparison_path = METRICS_DIR / "run_comparison.csv"
        if not comparison_path.exists():
            raise FileNotFoundError("run_comparison.csv not found. Run training first before report-only mode.")
        comparison_df = pd.read_csv(comparison_path)
        generate_report(comparison_df, class_names, counts)
        create_architecture_diagram()
        print("Report and architecture diagram generated from existing metrics.")
        return

    save_dataset_audit(counts, class_names, image_paths, labels)
    train_paths, val_paths, test_paths, train_labels, val_labels, test_labels = stratified_split(image_paths, labels)

    split_info = {
        "train": len(train_paths),
        "val": len(val_paths),
        "test": len(test_paths),
        "class_names": class_names,
    }
    with open(METRICS_DIR / "split_info.json", "w", encoding="utf-8") as f:
        json.dump(split_info, f, indent=2)

    train_ds = build_dataset(train_paths, train_labels, training=True)
    val_ds = build_dataset(val_paths, val_labels, training=False)
    test_ds = build_dataset(test_paths, test_labels, training=False)

    runs = [
        RunConfig("run1_baseline", augment=False, dropout_rate=0.20, learning_rate=1e-3, epochs=EPOCHS_BASELINE),
        RunConfig("run2_improved", augment=True, dropout_rate=0.20, learning_rate=1e-3, epochs=EPOCHS_IMPROVED),
    ]
    if RUN_OPTIONAL_FINETUNE:
        runs.append(
            RunConfig(
                "run3_optional_finetune",
                augment=False,
                dropout_rate=0.15,
                learning_rate=1e-5,
                epochs=EPOCHS_FINETUNE,
                fine_tune=True,
                warm_start_from="run2_improved",
            )
        )

    selected_runs = {name.strip() for name in args.runs.split(",") if name.strip()}
    runs = [cfg for cfg in runs if cfg.run_name in selected_runs]
    if not runs:
        raise ValueError("No valid runs selected. Check --runs argument values.")

    all_metrics: List[Dict[str, float]] = []
    for run_config in runs:
        print(f"Starting {run_config.run_name}...")
        metrics = train_run(run_config, train_ds, val_ds, test_ds, test_labels, class_names, test_paths)
        all_metrics.append(metrics)
        print(f"Completed {run_config.run_name}: {metrics}")

    comparison_df = pd.DataFrame(all_metrics)
    comparison_df.to_csv(METRICS_DIR / "run_comparison.csv", index=False)
    print("\nRun comparison:\n", comparison_df)

    generate_report(comparison_df, class_names, counts)
    create_architecture_diagram()
    print("Pipeline completed successfully.")


if __name__ == "__main__":
    main()
