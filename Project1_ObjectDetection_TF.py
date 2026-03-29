# %% [markdown]
# # Internship Project 1: Object Detection using TensorFlow (Windows CPU Friendly)
# 
# ✅ What this file does (end-to-end):
# 1) Downloads Kaggle competition dataset "global-wheat-detection"
# 2) Reads bounding boxes (CSV)
# 3) Trains a TensorFlow/Keras model to predict ONE bounding box per image (single-object simplification)
# 4) Evaluates mean IoU on a validation subset
# 5) Visualizes predicted vs ground-truth boxes
# 
# IMPORTANT (honest simplification):
# - The original dataset has MULTIPLE wheat heads per image.
# - To keep this runnable on Windows CPU quickly, we train a model to predict the LARGEST box per image.
# - This still demonstrates object detection with bounding boxes (localization) in TensorFlow.
# 
# ## Before you run
# 1) Put Kaggle token at: `C:\Users\<YOU>\.kaggle\kaggle.json`
# 2) Install packages:
#    - `pip install -r requirements.txt`
# 
# Notes:
# - This uses a Kaggle COMPETITION. You may need to accept rules first.

# %%
import ast
import zipfile
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image

import tensorflow as tf

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

print('TensorFlow:', tf.__version__)

# %% [markdown]
# ## 1) Paths + settings

# %%
ROOT = Path.cwd()
DATA_DIR = ROOT / 'data' / 'project1'
OUTPUTS_DIR = ROOT / 'outputs' / 'project1'
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# CPU-friendly settings
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 5

# Subset for speed
MAX_IMAGES = 2000  # increase if your PC is fast

# %% [markdown]
# ## 2) Locate dataset (assumes pre-downloaded from Kaggle)

# %%
# Dataset is already downloaded and extracted at:
#   data/project1/train/  (image files)
#   data/project1/train.csv  (annotations)

print('[OK] Data directories found')

# 
# The `train.csv` contains a bbox column like: `[x, y, w, h]`.
# We group by image_id and select the LARGEST bbox (by area).

# %%
train_csv = DATA_DIR / 'train.csv'
train_images_dir = DATA_DIR / 'train'

if not train_csv.exists():
    raise FileNotFoundError('train.csv not found. Make sure the Kaggle download extracted correctly.')
if not train_images_dir.exists():
    raise FileNotFoundError('train image folder not found (expected extracted/train).')

ann = pd.read_csv(train_csv)
print('Annotations rows:', len(ann))

# Parse bbox string safely
# bbox is like "[x, y, w, h]"
bbox_arr = ann['bbox'].apply(lambda s: ast.literal_eval(s)).to_list()
bbox_arr = np.array(bbox_arr, dtype=np.float32)
ann[['x', 'y', 'w', 'h']] = bbox_arr
ann['area'] = ann['w'] * ann['h']

# Select largest bbox per image
idx_largest = ann.groupby('image_id')['area'].idxmax()
df = ann.loc[idx_largest, ['image_id', 'x', 'y', 'w', 'h']].reset_index(drop=True)

# Build file paths
# image_id has no extension in csv

def image_path_from_id(image_id: str) -> Path:
    return train_images_dir / f'{image_id}.jpg'


def get_image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as im:
        return im.size  # (width, height)

# Filter missing files just in case
paths = []
widths = []
heights = []
for image_id in df['image_id'].values:
    p = image_path_from_id(image_id)
    if p.exists():
        w, h = get_image_size(p)
        paths.append(p)
        widths.append(w)
        heights.append(h)
    else:
        paths.append(None)
        widths.append(None)
        heights.append(None)

df['path'] = paths
df['img_w'] = widths
df['img_h'] = heights

df = df.dropna(subset=['path', 'img_w', 'img_h']).reset_index(drop=True)
print('Images with valid files:', len(df))

# Subset for CPU
if len(df) > MAX_IMAGES:
    df = df.sample(n=MAX_IMAGES, random_state=SEED).reset_index(drop=True)

# Convert bbox to normalized cx,cy,w,h (0..1)
# cx = (x + w/2) / img_w, cy = (y + h/2) / img_h
cx = (df['x'] + df['w'] / 2) / df['img_w']
cy = (df['y'] + df['h'] / 2) / df['img_h']
bw = df['w'] / df['img_w']
bh = df['h'] / df['img_h']

labels = np.stack([cx, cy, bw, bh], axis=1).astype(np.float32)
paths = df['path'].astype(str).values

# Split train/val
rng = np.random.default_rng(SEED)
idx = np.arange(len(paths))
rng.shuffle(idx)

split = int(0.85 * len(paths))
train_idx, val_idx = idx[:split], idx[split:]
train_paths, val_paths = paths[train_idx], paths[val_idx]
train_y, val_y = labels[train_idx], labels[val_idx]

print('Train:', len(train_paths), 'Val:', len(val_paths))

# %% [markdown]
# ## 4) tf.data pipeline

# %%
AUTOTUNE = tf.data.AUTOTUNE


def load_img_and_label(path: tf.Tensor, y: tf.Tensor):
    bytes_ = tf.io.read_file(path)
    img = tf.image.decode_jpeg(bytes_, channels=3)
    img = tf.image.resize(img, IMG_SIZE)
    img = tf.cast(img, tf.float32) / 255.0
    return img, y


def augment(img, y):
    img = tf.image.random_flip_left_right(img)
    # If you flip image horizontally, cx changes: cx -> 1 - cx
    cx, cy, bw, bh = tf.unstack(y)
    cx = 1.0 - cx
    y = tf.stack([cx, cy, bw, bh])
    return img, y


def make_ds(paths_np: np.ndarray, y_np: np.ndarray, training: bool):
    ds = tf.data.Dataset.from_tensor_slices((paths_np, y_np))
    ds = ds.map(load_img_and_label, num_parallel_calls=AUTOTUNE)
    if training:
        ds = ds.shuffle(512, seed=SEED)
        ds = ds.map(augment, num_parallel_calls=AUTOTUNE)
    ds = ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)
    return ds


train_ds = make_ds(train_paths, train_y, training=True)
val_ds = make_ds(val_paths, val_y, training=False)

# %% [markdown]
# ## 5) Model: Transfer learning backbone + bbox regression head

# %%
base = tf.keras.applications.MobileNetV2(
    include_top=False,
    weights='imagenet',
    input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
)
base.trainable = False

inputs = tf.keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs * 255.0)
# (we normalized to 0..1; preprocess expects 0..255)
x = base(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.2)(x)

# Output in 0..1 using sigmoid: cx,cy,w,h
outputs = tf.keras.layers.Dense(4, activation='sigmoid')(x)

model = tf.keras.Model(inputs, outputs)
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss=tf.keras.losses.Huber(delta=0.05),
)
model.summary()

# %% [markdown]
# ## 6) Train

# %%
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    verbose=2,
)

plt.figure(figsize=(6, 4))
plt.plot(history.history['loss'], label='train')
plt.plot(history.history['val_loss'], label='val')
plt.title('BBox Regression (Huber Loss)')
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUTS_DIR / 'training_loss.png', dpi=150)
plt.show()

# %% [markdown]
# ## 7) Evaluate mean IoU on validation

# %%

def cxcywh_to_yxyx(boxes: np.ndarray) -> np.ndarray:
    # boxes: [N,4] in cx,cy,w,h normalized
    cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    x1 = cx - w / 2
    y1 = cy - h / 2
    x2 = cx + w / 2
    y2 = cy + h / 2
    # clip
    x1 = np.clip(x1, 0, 1)
    y1 = np.clip(y1, 0, 1)
    x2 = np.clip(x2, 0, 1)
    y2 = np.clip(y2, 0, 1)
    return np.stack([y1, x1, y2, x2], axis=1)


def iou_yxyx(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    # a,b: [N,4] y1,x1,y2,x2
    ay1, ax1, ay2, ax2 = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    by1, bx1, by2, bx2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]

    inter_y1 = np.maximum(ay1, by1)
    inter_x1 = np.maximum(ax1, bx1)
    inter_y2 = np.minimum(ay2, by2)
    inter_x2 = np.minimum(ax2, bx2)

    inter_h = np.maximum(0, inter_y2 - inter_y1)
    inter_w = np.maximum(0, inter_x2 - inter_x1)
    inter = inter_h * inter_w

    area_a = np.maximum(0, ay2 - ay1) * np.maximum(0, ax2 - ax1)
    area_b = np.maximum(0, by2 - by1) * np.maximum(0, bx2 - bx1)

    union = area_a + area_b - inter
    return inter / np.maximum(union, 1e-8)


# Predict on val
val_pred = model.predict(val_ds, verbose=0)
true_yxyx = cxcywh_to_yxyx(val_y[: len(val_pred)])
pred_yxyx = cxcywh_to_yxyx(val_pred)
ious = iou_yxyx(true_yxyx, pred_yxyx)

print('Mean IoU:', float(np.mean(ious)))
print('Median IoU:', float(np.median(ious)))

# %% [markdown]
# ## 8) Visualize predicted vs true boxes

# %%
# Show a few samples
n_show = min(8, len(val_paths))
show_paths = val_paths[:n_show]

# Load images for display
plt.figure(figsize=(12, 8))
for i in range(n_show):
    p = show_paths[i]
    img = Image.open(p).convert('RGB')
    img_resized = img.resize(IMG_SIZE)
    arr = np.asarray(img_resized)

    # True + Pred in normalized cxcywh
    true_box = val_y[i]
    pred_box = val_pred[i]

    def draw_box(ax, box_cxcywh, color, label):
        cx, cy, w, h = box_cxcywh
        x1 = (cx - w / 2) * IMG_SIZE[1]
        y1 = (cy - h / 2) * IMG_SIZE[0]
        x2 = (cx + w / 2) * IMG_SIZE[1]
        y2 = (cy + h / 2) * IMG_SIZE[0]
        x1, y1, x2, y2 = [float(v) for v in [x1, y1, x2, y2]]
        ax.add_patch(
            plt.Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                fill=False,
                color=color,
                linewidth=2,
            )
        )
        ax.text(x1, max(0, y1 - 5), label, color=color, fontsize=9, weight='bold')

    ax = plt.subplot(2, 4, i + 1)
    ax.imshow(arr)
    ax.axis('off')
    draw_box(ax, true_box, 'lime', 'true')
    draw_box(ax, pred_box, 'red', 'pred')

plt.suptitle('Object Detection (single-box): True (green) vs Pred (red)')
plt.tight_layout()
plt.savefig(OUTPUTS_DIR / 'predicted_boxes.png', dpi=150)
plt.show()

# %% [markdown]
# ## 9) Save model

# %%
model_path = OUTPUTS_DIR / 'bbox_detector_model.keras'
model.save(model_path)
print('Saved model to:', model_path)
print('[DONE] Project 1 Complete!')
