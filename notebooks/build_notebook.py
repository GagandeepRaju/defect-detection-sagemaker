"""Builds train_defect_classifier.ipynb from the cells below.

    python notebooks/build_notebook.py notebooks/train_defect_classifier.ipynb

It also writes the code cells as train_defect_classifier_smoke.py next to the
notebook. Run that with VISA_SMOKE=1 to exercise every step on a tiny synthetic
dataset with an untrained network (no download, no GPU, about a minute)."""

import json
import sys

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)})


def code(text):
    cells.append(
        {
            "cell_type": "code",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": text.strip("\n").splitlines(True),
        }
    )


md("""
# Train the product defect classifier

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GagandeepRaju/defect-detection-sagemaker/blob/main/notebooks/train_defect_classifier.ipynb)

This notebook trains the model behind the defect detection demo and packages it for an Amazon SageMaker endpoint.

**How to run it:** in Colab choose **Runtime > Change runtime type > T4 GPU**, then **Runtime > Run all**. It takes about 30 to 40 minutes. At the end, two files download to your computer: `model.tar.gz` (the model for SageMaker) and `artifacts.zip` (metrics and sample images for the app).

**Data:** the [Visual Anomaly (VisA) dataset](https://registry.opendata.aws/visa/) from Amazon Science, licensed CC BY 4.0. It has 10,821 photos of 12 kinds of product (circuit boards, capsules, candles and more), each labelled normal or anomalous.

**Model:** EfficientNetV2-B0 pretrained on ImageNet, fine-tuned to answer one question about a photo: is this product defective? The exported model also returns a heatmap of the regions that pushed it towards "defective".
""")

code("""
import json, os, random, shutil, tarfile, time, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_auc_score

# A tiny synthetic run used to test this notebook end to end without the real data.
SMOKE = os.environ.get("VISA_SMOKE") == "1"

SEED = 42
IMG = 96 if SMOKE else 384           # input size; defects are small, so keep detail
BATCH = 8 if SMOKE else 32
HEAD_EPOCHS = 1 if SMOKE else 3      # train only the new classification layer
FINE_TUNE_EPOCHS = 1 if SMOKE else 12  # then fine-tune the whole network
WORK = Path(os.environ.get("VISA_WORK", "/content/visa_work"))
DATA_URL = "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar"

random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)
WORK.mkdir(parents=True, exist_ok=True)
print("TensorFlow", tf.__version__, "| GPU:", tf.config.list_physical_devices("GPU") or "none (training will be slow)")
""")

md("## 1. Download the dataset")

code("""
RAW = WORK / "raw"
if SMOKE:
    # Synthetic stand-in with the same folder layout: a "defect" is a dark square.
    rng = np.random.default_rng(SEED)
    for category in ["pcb1", "candle"]:
        for label, count in [("Normal", 40), ("Anomaly", 16)]:
            folder = RAW / "VisA" / category / "Data" / "Images" / label
            folder.mkdir(parents=True, exist_ok=True)
            for i in range(count):
                pixels = rng.integers(120, 200, (160, 200, 3), dtype=np.uint8)
                if label == "Anomaly":
                    y, x = rng.integers(20, 110, 2)
                    pixels[y:y + 30, x:x + 30] = 10
                Image.fromarray(pixels).save(folder / f"{i:03d}.JPG", quality=90)
elif not RAW.exists():
    tar_path = WORK / "VisA.tar"
    !wget -q --show-progress -O {tar_path} {DATA_URL}
    with tarfile.open(tar_path) as tar:
        tar.extractall(RAW)
    tar_path.unlink()
print("Dataset ready in", RAW)
""")

md("## 2. Index the images\n\nThe label comes from the folder each photo is in (`Normal` or `Anomaly`), and the product type from the folder above `Data`.")

code("""
rows = []
for path in sorted(RAW.rglob("*")):
    if path.suffix.lower() not in {".jpg", ".jpeg", ".png"} or path.name.startswith("."):
        continue
    parts = [p.lower() for p in path.parts]
    if "images" not in parts:
        continue  # skips the pixel masks
    label_folder = path.parent.name.lower()
    if label_folder not in {"normal", "anomaly"}:
        continue
    category = path.parts[parts.index("images") - 2]
    rows.append({"path": str(path), "category": category, "defect": int(label_folder == "anomaly")})

df = pd.DataFrame(rows)
assert len(df) > 0, "No images found. Check the download step."
summary = df.groupby("category")["defect"].agg(images="count", defective="sum")
summary["defect_share"] = (summary["defective"] / summary["images"]).round(3)
print(summary.to_string())
print(f"\\nTotal: {len(df)} images, {df.defect.sum()} defective ({df.defect.mean():.1%})")
""")

md("## 3. Split into train, validation and test\n\n70 / 15 / 15, stratified so every product type and both labels appear in each part. The test set is used once, at the end.")

code("""
df["split"] = "train"
rng = np.random.default_rng(SEED)
for _, group in df.groupby(["category", "defect"]):
    order = rng.permutation(group.index.values)
    held_out = max(1, round(0.15 * len(group)))
    df.loc[order[:held_out], "split"] = "test"
    df.loc[order[held_out:2 * held_out], "split"] = "val"
print(df.groupby(["split", "defect"]).size().unstack(fill_value=0).rename(columns={0: "normal", 1: "defective"}))
""")

md("## 4. Resize once\n\nThe originals are large. Resizing them once up front makes every training epoch much faster.")

code("""
CACHE = WORK / f"cache_{IMG}"
CACHE.mkdir(exist_ok=True)

def resize_one(item):
    index, source = item
    target = CACHE / f"{index:06d}.jpg"
    if not target.exists():
        with Image.open(source) as image:
            image.draft("RGB", (IMG * 2, IMG * 2))  # fast reduced-size JPEG decoding
            image.convert("RGB").resize((IMG, IMG), Image.BILINEAR).save(target, quality=92)
    return str(target)

start = time.time()
with ThreadPoolExecutor(8) as pool:
    df["cached"] = list(pool.map(resize_one, zip(df.index, df.path)))
print(f"Resized {len(df)} images to {IMG}x{IMG} in {time.time() - start:.0f}s")
""")

md("## 5. Input pipeline\n\nTraining images get random flips and small brightness and contrast changes. Pixel values stay in 0 to 255, because EfficientNetV2 does its own scaling.")

code("""
def load(path, label):
    image = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
    image = tf.ensure_shape(tf.cast(image, tf.float32), [IMG, IMG, 3])
    return image, label

def augment(image, label):
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_flip_up_down(image)
    image = tf.image.random_brightness(image, 20.0)
    image = tf.image.random_contrast(image, 0.85, 1.15)
    return tf.clip_by_value(image, 0.0, 255.0), label

def dataset(split, training=False):
    part = df[df.split == split]
    ds = tf.data.Dataset.from_tensor_slices((part.cached.values, part.defect.values.astype("float32")))
    if training:
        ds = ds.shuffle(len(part), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        ds = ds.map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(BATCH).prefetch(tf.data.AUTOTUNE)

train_ds, val_ds, test_ds = dataset("train", training=True), dataset("val"), dataset("test")

# Defects are rare, so each one counts for more during training.
train_part = df[df.split == "train"]
class_weight = {0: 1.0, 1: float((train_part.defect == 0).sum() / max(1, (train_part.defect == 1).sum()))}
print("Class weights:", class_weight)
""")

md("## 6. Build and train the model\n\nFirst only the new output layer is trained, with the pretrained network frozen. Then the whole network is fine-tuned at a low learning rate, keeping the best epoch by validation AUC.")

code("""
keras = tf.keras
base = keras.applications.EfficientNetV2B0(
    include_top=False, weights=None if SMOKE else "imagenet", input_shape=(IMG, IMG, 3)
)
inputs = keras.Input((IMG, IMG, 3), name="image")
features = base(inputs, training=False)  # keeps batch-norm statistics fixed while fine-tuning
pooled = keras.layers.GlobalAveragePooling2D(name="pool")(features)
pooled = keras.layers.Dropout(0.3)(pooled)
output = keras.layers.Dense(1, activation="sigmoid", name="defect")(pooled)
model = keras.Model(inputs, output, name="defect_classifier")

def compile_model(learning_rate):
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss="binary_crossentropy",
        metrics=[keras.metrics.AUC(name="auc"), keras.metrics.BinaryAccuracy(name="accuracy")],
    )

base.trainable = False
compile_model(1e-3)
model.fit(train_ds, validation_data=val_ds, epochs=HEAD_EPOCHS, class_weight=class_weight)

base.trainable = True
compile_model(1e-4)
best_weights = WORK / "best.weights.h5"
history = model.fit(
    train_ds, validation_data=val_ds, epochs=FINE_TUNE_EPOCHS, class_weight=class_weight,
    callbacks=[
        keras.callbacks.ModelCheckpoint(best_weights, monitor="val_auc", mode="max",
                                        save_best_only=True, save_weights_only=True),
        keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=4),
    ],
)
model.load_weights(best_weights)
""")

md("## 7. Evaluate on the held-out test set\n\nThe decision threshold is chosen on the validation set (best F1 for the defective class) and then applied, unchanged, to the test set.")

code("""
def scores(split):
    part = df[df.split == split]
    return part, model.predict(dataset(split), verbose=0).reshape(-1)

val_part, val_scores = scores("val")
precision, recall, thresholds = precision_recall_curve(val_part.defect, val_scores)
f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
threshold = float(thresholds[int(np.argmax(f1[:-1]))]) if len(thresholds) else 0.5

test_part, test_scores = scores("test")
predicted = (test_scores >= threshold).astype(int)
tn, fp, fn, tp = confusion_matrix(test_part.defect, predicted, labels=[0, 1]).ravel()

def auc_or_none(labels, values):
    return round(float(roc_auc_score(labels, values)), 4) if len(set(labels)) == 2 else None

metrics = {
    "dataset": "VisA (CC BY 4.0), https://registry.opendata.aws/visa/",
    "model": "EfficientNetV2-B0, ImageNet weights, fine-tuned",
    "image_size": IMG,
    "threshold": round(threshold, 4),
    "images": {"train": int((df.split == "train").sum()), "val": len(val_part), "test": len(test_part)},
    "test": {
        "auc": auc_or_none(test_part.defect, test_scores),
        "accuracy": round(float((predicted == test_part.defect).mean()), 4),
        "defect_recall": round(float(tp / max(1, tp + fn)), 4),
        "defect_precision": round(float(tp / max(1, tp + fp)), 4),
        "confusion": {"good_as_good": int(tn), "good_as_defective": int(fp),
                      "defective_as_good": int(fn), "defective_as_defective": int(tp)},
    },
    "per_category": {
        category: {
            "auc": auc_or_none(test_part.defect[mask], test_scores[mask.values]),
            "defect_recall": round(float(predicted[mask.values][test_part.defect[mask] == 1].mean()), 4)
            if (test_part.defect[mask] == 1).any() else None,
            "test_images": int(mask.sum()),
        }
        for category in sorted(test_part.category.unique())
        for mask in [test_part.category == category]
    },
    "smoke_test": SMOKE,
}
print(json.dumps(metrics["test"], indent=2))
print(pd.DataFrame(metrics["per_category"]).T.to_string())
""")

md("""
## 8. Export for SageMaker

The exported model takes the raw bytes of a JPEG or PNG, so the app can send an uploaded photo as it is. It returns the probability that the product is defective and a coarse heatmap (a class activation map: the last convolutional features weighted by the output layer) showing which regions pushed the score up.
""")

code("""
feature_model = keras.Model(inputs, [features, output])
dense = model.get_layer("defect")

@tf.function(input_signature=[tf.TensorSpec([None], tf.string, name="image_bytes")])
def serve(image_bytes):
    def to_pixels(data):
        image = tf.io.decode_image(data, channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        return tf.image.resize(tf.cast(image, tf.float32), [IMG, IMG], antialias=True)

    images = tf.map_fn(to_pixels, image_bytes, fn_output_signature=tf.float32)
    feature_maps, probability = feature_model(images, training=False)
    heat = tf.einsum("bhwc,c->bhw", feature_maps, dense.kernel.value[:, 0]) + dense.bias.value[0]
    heat = tf.nn.relu(heat)
    heat = heat / (tf.reduce_max(heat, axis=[1, 2], keepdims=True) + 1e-6)
    return {"defect_probability": tf.reshape(probability, [-1]), "heatmap": heat}

EXPORT = WORK / "export" / "defect" / "1"   # <model name>/<version>, as TensorFlow Serving expects
shutil.rmtree(WORK / "export", ignore_errors=True)
# Keras's export archive records every variable the function uses in the form
# TensorFlow Serving needs. A plain tf.saved_model.save of a Keras 3 model loads
# in Python but fails in TensorFlow Serving with "Could not find variable".
archive = keras.export.ExportArchive()
archive.add_endpoint("serving_default", serve)
archive.write_out(str(EXPORT), verbose=False)

# Check 1: load the export in Python. Bytes in, score and heatmap out.
reloaded = tf.saved_model.load(str(EXPORT)).signatures["serving_default"]
check = test_part.sort_values("defect").iloc[[0, -1]]
result = reloaded(image_bytes=tf.constant([Path(p).read_bytes() for p in check.path]))
for (_, row), probability in zip(check.iterrows(), result["defect_probability"].numpy()):
    print(f"{row.category:12s} actual={'defective' if row.defect else 'good':9s} score={probability:.3f}")
print("heatmap shape:", result["heatmap"].shape)

# Check 2: the export must give the same scores as the model that was just evaluated.
same = test_part.head(8)
same_bytes = [Path(p).read_bytes() for p in same.cached]
exported = reloaded(image_bytes=tf.constant(same_bytes))["defect_probability"].numpy()
difference = float(np.abs(exported - test_scores[:len(same)]).max())
assert difference < 1e-3, f"Exported model disagrees with the trained model by {difference}"
print(f"Exported model matches the trained model (largest difference {difference:.1e})")

# Check 3: load it the way TensorFlow Serving does, in a session that runs the
# export's own restore step, and compare again. This is what SageMaker will do.
with tf.Graph().as_default(), tf.compat.v1.Session() as session:
    served = tf.compat.v1.saved_model.load(session, ["serve"], str(EXPORT)).signature_def["serving_default"]
    served_scores = session.run(
        served.outputs["defect_probability"].name,
        {served.inputs["image_bytes"].name: np.array(same_bytes, dtype=object)},
    )
difference = float(np.abs(served_scores - exported).max())
assert difference < 1e-3, f"The served model disagrees with the trained model by {difference}"
print(f"Loads and answers the way TensorFlow Serving will (largest difference {difference:.1e})")
""")

md("## 9. Package and download\n\n`model.tar.gz` goes to SageMaker. `artifacts.zip` holds the metrics and a few sample photos for the demo app.")

code("""
model_tar = WORK / "model.tar.gz"
with tarfile.open(model_tar, "w:gz") as tar:
    tar.add(WORK / "export" / "defect", arcname="defect")

ARTIFACTS = WORK / "artifacts"
shutil.rmtree(ARTIFACTS, ignore_errors=True)
(ARTIFACTS / "samples").mkdir(parents=True)
samples = []
for defect in (1, 0):  # one defective and one good photo from each of up to six product types
    pool = test_part[test_part.defect == defect].groupby("category").head(1).head(6)
    for _, row in pool.iterrows():
        name = f"{row.category}_{'defective' if defect else 'good'}.jpg"
        with Image.open(row.path) as image:
            image = image.convert("RGB")
            image.thumbnail((900, 900))
            image.save(ARTIFACTS / "samples" / name, quality=85)
        samples.append({"file": name, "category": row.category, "label": "defective" if defect else "good"})
metrics["samples"] = samples
(ARTIFACTS / "metrics.json").write_text(json.dumps(metrics, indent=2))

artifacts_zip = WORK / "artifacts.zip"
with zipfile.ZipFile(artifacts_zip, "w", zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(ARTIFACTS.rglob("*")):
        if path.is_file():
            archive.write(path, path.relative_to(ARTIFACTS))

print(f"model.tar.gz: {model_tar.stat().st_size / 1e6:.1f} MB | artifacts.zip: {artifacts_zip.stat().st_size / 1e6:.1f} MB")
if not SMOKE:
    from google.colab import files
    files.download(str(model_tar))
    files.download(str(artifacts_zip))
""")

notebook = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"gpuType": "T4", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
out = sys.argv[1]
with open(out, "w") as f:
    json.dump(notebook, f, indent=1)

# Also write the code cells as a script, for the local smoke test.
with open(out.replace(".ipynb", "_smoke.py"), "w") as f:
    for cell in cells:
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            source = "\n".join(line for line in source.splitlines() if not line.strip().startswith("!"))
            f.write(source + "\n\n")
print("wrote", out)
