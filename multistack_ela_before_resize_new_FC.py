# ============================================================
# Installs & imports
# ============================================================

# !pip -q install kagglehub

import os
import io
import copy
import time
import random
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from datetime import datetime
from zoneinfo import ZoneInfo

from PIL import Image, ImageChops, ImageEnhance

import kagglehub

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

# ============================================================
# 0) Reproducibility helper and runtime/device setup.
# ============================================================


def seed_everything(seed: int = 1):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

device = "cuda:3" if torch.cuda.is_available() else "cpu"
device_type = torch.device(device).type
use_amp = device_type == "cuda"

# Run the entire pipeline once per seed, back to back.
SEEDS = [1, 2, 3]

print("Seeds to run (in order):", SEEDS)
print("Device:", device_type)

# ============================================================
# 1) Locate the 140k Real-and-Fake-Faces dataset.
# ============================================================

dataset_path = kagglehub.dataset_download("xhlulu/140k-real-and-fake-faces")
print("Downloaded path:", dataset_path)

candidate_roots = [
    "/kaggle/input/140k-real-and-fake-faces/real_vs_fake/real-vs-fake",
    os.path.join(dataset_path, "real_vs_fake", "real-vs-fake"),
    os.path.join(dataset_path, "real-vs-fake"),
]

DATA_ROOT = None
for p in candidate_roots:
    if os.path.isdir(p):
        DATA_ROOT = p
        break

if DATA_ROOT is None:
    raise FileNotFoundError(
        "Could not locate dataset root. Print dataset_path and inspect the folders."
    )

print("Using DATA_ROOT:", DATA_ROOT)
print("Train folders:", os.listdir(os.path.join(DATA_ROOT, "train")))
print("Valid folders:", os.listdir(os.path.join(DATA_ROOT, "valid")))
print("Test folders:", os.listdir(os.path.join(DATA_ROOT, "test")))

# ============================================================
# 2) Experiment configuration.
# ============================================================

IMG_SIZE = 224

ELA_QUALITIES = [10, 50, 90]   # one ELA map per quality -> stacked into a (K, H, W) volume
ELA_SCALE = 1.0

NUM_ELA_CHANNELS = len(ELA_QUALITIES)  # CNN input channels auto-adjust to the number of qualities

BATCH_SIZE = 32
EPOCHS = 10
NUM_WORKERS = 2

FIXED_THRESHOLD = 0.5

LEARNING_RATE = 1e-3
LEARNING_RATE_DECAY = 1e-6

DRIVE_BASE_DIR = "/home/nirthika/My/Exp/DeepFake/Manuscript/Multi-Stack-ELA/"
PROJECT_DIR = os.path.join(DRIVE_BASE_DIR, "multistack_ela_before_resize_new_FC")
os.makedirs(PROJECT_DIR, exist_ok=True)

# Sri Lanka timezone, used to timestamp every epoch (start / end / duration).
SRI_LANKA_TZ = ZoneInfo("Asia/Colombo")

print("Config ready:")
print(f"  IMG_SIZE={IMG_SIZE}")
print(f"  ELA_QUALITIES={ELA_QUALITIES}")
print(f"  NUM_ELA_CHANNELS={NUM_ELA_CHANNELS}")
print(f"  ELA_SCALE={ELA_SCALE}")
print(f"  BATCH_SIZE={BATCH_SIZE}")
print(f"  EPOCHS={EPOCHS}")
print(f"  NUM_WORKERS={NUM_WORKERS}")
print(f"  FIXED_THRESHOLD={FIXED_THRESHOLD}")
print(f"  LEARNING_RATE={LEARNING_RATE}")
print(f"  LEARNING_RATE_DECAY={LEARNING_RATE_DECAY}")
print(f"  SEEDS={SEEDS}")
print(f"  PROJECT_DIR={PROJECT_DIR}")

# ============================================================
# 3) Multi-quality ELA (stacked response volume) transform.
# ============================================================


def ela_single_channel(
    pil_img: Image.Image,
    quality: int = 50,
    ela_scale: float = 1.0,
) -> np.ndarray:
    """Compute one grayscale Error Level Analysis map for a single JPEG quality.

    The input image is recompressed at JPEG `quality`, then the pixel-wise
    difference from the input image is brightness-scaled so the strongest
    error reaches 255. Returns a float32 array in [0, 1] with shape (H, W).
    """
    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")

    buffer = io.BytesIO()
    pil_img.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)

    recompressed = Image.open(buffer).convert("RGB")
    diff = ImageChops.difference(pil_img, recompressed)

    extrema = diff.getextrema()
    max_diff = max(channel_max for _, channel_max in extrema)

    if max_diff == 0:
        max_diff = 1

    factor = (255.0 / max_diff) * ela_scale
    diff = ImageEnhance.Brightness(diff).enhance(factor)

    diff = diff.convert("L")
    arr = np.asarray(diff, dtype=np.float32) / 255.0

    return arr


def stacked_multi_quality_response_volume(
    pil_img: Image.Image,
    qualities=(10, 50, 90),
    ela_scale: float = 1.0,
) -> np.ndarray:
    channels = [
        ela_single_channel(
            pil_img,
            quality=q,
            ela_scale=ela_scale,
        )
        for q in qualities
    ]

    volume = np.stack(channels, axis=0)
    return volume


def resize_response_volume(
    volume: np.ndarray,
    img_size: int = 224,
) -> np.ndarray:
    resized_channels = []

    for channel in volume:
        channel_uint8 = (np.clip(channel, 0.0, 1.0) * 255).astype(np.uint8)
        channel_img = Image.fromarray(channel_uint8)

        channel_img = channel_img.resize(
            (img_size, img_size),
            Image.Resampling.BILINEAR,
        )

        channel_arr = np.asarray(channel_img, dtype=np.float32) / 255.0
        resized_channels.append(channel_arr)

    resized_volume = np.stack(resized_channels, axis=0)
    return resized_volume

# ============================================================
# 4) Dataset: MULTI-STACK ELA BEFORE RESIZE.
# ============================================================


class RealFakeDataset(Dataset):
    def __init__(
        self,
        root_dir: str,
        split: str,
        img_size: int = 224,
        ela_qualities=(10, 50, 90),
        use_ela: bool = True,
        ela_scale: float = 1.0,
        shuffle_samples: bool = False,
        seed: int = 1,
    ):
        self.img_size = img_size
        self.ela_qualities = ela_qualities
        self.use_ela = use_ela
        self.ela_scale = ela_scale

        real_dir = os.path.join(root_dir, split, "real")
        fake_dir = os.path.join(root_dir, split, "fake")

        if not os.path.isdir(real_dir):
            raise FileNotFoundError(f"Real directory not found: {real_dir}")

        if not os.path.isdir(fake_dir):
            raise FileNotFoundError(f"Fake directory not found: {fake_dir}")

        self.samples = []

        # Match the referenced base ELA code: real=1, fake=0.
        for fname in sorted(os.listdir(real_dir)):
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                self.samples.append((os.path.join(real_dir, fname), 1))

        for fname in sorted(os.listdir(fake_dir)):
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                self.samples.append((os.path.join(fake_dir, fname), 0))

        if shuffle_samples:
            rng = random.Random(seed)
            rng.shuffle(self.samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]

        # 1) Raw image
        img = Image.open(path).convert("RGB")

        if self.use_ela:
            # 2) Compute the stacked multi-quality ELA volume from the RAW image
            volume = stacked_multi_quality_response_volume(
                img,
                qualities=self.ela_qualities,
                ela_scale=self.ela_scale,
            )

            # 3) Resize the stacked volume AFTER ELA computation
            arr = resize_response_volume(
                volume,
                img_size=self.img_size,
            )
        else:
            gray = img.convert("L")
            gray = gray.resize((self.img_size, self.img_size), Image.BILINEAR)
            gray_arr = np.asarray(gray, dtype=np.float32) / 255.0
            arr = np.stack([gray_arr] * len(self.ela_qualities), axis=0)

        x = torch.from_numpy(arr).float()
        y = torch.tensor(label, dtype=torch.float32)

        return x, y

# ============================================================
# 5) CNN model.
# ============================================================


class CNN(nn.Module):
    def __init__(self, in_channels: int = NUM_ELA_CHANNELS):
        super().__init__()

        def bn(ch: int):
            return nn.BatchNorm2d(ch, eps=1e-3)

        self.bn0 = nn.BatchNorm2d(in_channels, eps=1e-3)

        self.b1 = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            bn(64),
        )

        self.b2 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            bn(64),
            nn.Dropout(0.1),
        )

        self.b3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            bn(128),
            nn.Dropout(0.1),
        )

        self.b4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            bn(256),
            nn.Dropout(0.1),
        )

        self.b5 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            bn(512),
            nn.Dropout(0.1),
        )

        self.b6 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            bn(512),
            nn.Dropout(0.1),
        )

        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.flat = nn.Flatten()

        self.fc1 = nn.Linear(512, 256)
        self.do1 = nn.Dropout(0.5)

        self.fc2 = nn.Linear(256, 1)

    def forward(self, x):
        x = self.bn0(x)

        x = self.b1(x)
        x = self.b2(x)
        x = self.b3(x)
        x = self.b4(x)
        x = self.b5(x)
        x = self.b6(x)

        x = self.gap(x)
        x = self.flat(x)

        x = self.do1(F.relu(self.fc1(x)))

        return self.fc2(x)

# ============================================================
# 6) Metric helpers.
# ============================================================

@torch.no_grad()
def collect_probs(model, loader):
    """Return true labels and predicted P(real) probabilities for a loader."""
    model.eval()

    ys = []
    probs = []

    for x, y in loader:
        x = x.to(device, non_blocking=True)

        logits = model(x)
        prob_real = torch.sigmoid(logits).cpu().numpy().reshape(-1)

        probs.append(prob_real)
        ys.append(y.numpy().reshape(-1))

    y_true = np.concatenate(ys)
    y_prob = np.concatenate(probs)

    return y_true, y_prob


def compute_metrics(y_true, y_prob, threshold=0.5):
    """Compute fixed-threshold metrics with fake as the reported positive class."""
    # Because real=1 and fake=0, thresholding P(real) gives class labels directly.
    y_pred = (y_prob >= threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    metrics = {
        "acc": accuracy_score(y_true, y_pred),

        # Fake-class metrics: fake is label 0 in the referenced base code.
        "precision_fake": precision_score(
            y_true,
            y_pred,
            pos_label=0,
            zero_division=0,
        ),
        "recall_fake": recall_score(
            y_true,
            y_pred,
            pos_label=0,
            zero_division=0,
        ),
        "f1_fake": f1_score(
            y_true,
            y_pred,
            pos_label=0,
            zero_division=0,
        ),

        # y_prob is P(real), so these two correspond to label 1 (real).
        "roc_auc": roc_auc_score(y_true, y_prob),

        "cm": cm,
        "threshold": threshold,
    }

    return metrics


def metrics_to_log_line(epoch, train_loss, train_acc, val_metrics, test_metrics):
    return (
        f"epoch={epoch:02d} | "
        f"train_loss={train_loss:.6f} | "
        f"train_acc={train_acc:.6f} | "
        f"val_acc={val_metrics['acc']:.6f} | "
        f"val_precision_fake={val_metrics['precision_fake']:.6f} | "
        f"val_recall_fake={val_metrics['recall_fake']:.6f} | "
        f"val_f1_fake={val_metrics['f1_fake']:.6f} | "
        f"val_auc={val_metrics['roc_auc']:.6f} | "
        f"test_acc_passive={test_metrics['acc']:.6f} | "
        f"test_precision_fake_passive={test_metrics['precision_fake']:.6f} | "
        f"test_recall_fake_passive={test_metrics['recall_fake']:.6f} | "
        f"test_f1_fake_passive={test_metrics['f1_fake']:.6f} | "
        f"test_auc_passive={test_metrics['roc_auc']:.6f} | "

    )


def print_metric_block(title, metrics):
    print(f"\n=== {title} ===")
    for key in ["acc", "precision_fake", "recall_fake", "f1_fake", "roc_auc"]:
        print(f"{key}: {metrics[key]:.4f}")
    print("threshold:", f"{metrics['threshold']:.2f}")
    print(
        "Confusion matrix format (labels=[0,1] => [fake, real]): "
        "[[fake->fake, fake->real], [real->fake, real->real]]"
    )
    print(metrics["cm"])


def print_epoch_details(epoch, total_epochs, train_loss, train_acc, val_metrics, test_metrics, current_lr):
    print(f"--- Epoch {epoch:02d}/{total_epochs} details ---")
    print(f"  Learning rate       : {current_lr:.8f}")
    print(f"  Train  | loss={train_loss:.6f} | acc={train_acc:.6f}")
    print(
        "  Val    | "
        f"acc={val_metrics['acc']:.6f} | "
        f"precision={val_metrics['precision_fake']:.6f} | "
        f"recall={val_metrics['recall_fake']:.6f} | "
        f"f1={val_metrics['f1_fake']:.6f} | "
        f"auc={val_metrics['roc_auc']:.6f} | "
    )
    print(
        "  Test   | "
        f"acc={test_metrics['acc']:.6f} | "
        f"precision={test_metrics['precision_fake']:.6f} | "
        f"recall={test_metrics['recall_fake']:.6f} | "
        f"f1={test_metrics['f1_fake']:.6f} | "
        f"auc={test_metrics['roc_auc']:.6f} | "
    )

# ============================================================
# 7) Plotting helpers - every graph is saved to file only, never shown.
# ============================================================


def save_training_curves(history, best_epoch, save_path):
    """Same 3-panel figure as the multi-stack notebook (loss / accuracy / AUC),
    saved to `save_path` instead of being displayed inline."""
    epochs_list = [h["epoch"] for h in history]
    train_losses = [h["train_loss"] for h in history]
    train_accs = [h["train_acc"] for h in history]
    val_accs = [h["val_acc"] for h in history]
    test_accs = [h["test_acc_passive"] for h in history]
    val_aucs = [h["val_auc"] for h in history]
    test_aucs = [h["test_auc_passive"] for h in history]

    plt.figure(figsize=(16, 4))

    plt.subplot(1, 3, 1)
    plt.plot(epochs_list, train_losses, marker="o", label="Train loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.grid(True)
    plt.legend()

    plt.subplot(1, 3, 2)
    plt.plot(epochs_list, train_accs, marker="o", label="Train accuracy")
    plt.plot(epochs_list, val_accs, marker="s", label="Validation accuracy")
    plt.plot(epochs_list, test_accs, marker="^", label="Passive test accuracy")
    plt.axvline(best_epoch, linestyle="--", label=f"Best val epoch {best_epoch}")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Accuracy Curves")
    plt.grid(True)
    plt.legend()

    plt.subplot(1, 3, 3)
    plt.plot(epochs_list, val_aucs, marker="s", label="Validation AUC")
    plt.plot(epochs_list, test_aucs, marker="^", label="Passive test AUC")
    plt.axvline(best_epoch, linestyle="--", label=f"Best val epoch {best_epoch}")
    plt.xlabel("Epoch")
    plt.ylabel("AUC")
    plt.title("AUC Curves")
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def save_confusion_matrix_plot(cm, title, save_path):
    """Same confusion-matrix figure as the multi-stack notebook, saved to
    `save_path` instead of being displayed inline."""
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm)
    ax.set_title(title)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["fake", "real"])
    ax.set_yticklabels(["fake", "real"])

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")

    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

# ============================================================
# 8) Training loop for one epoch.
# ============================================================


def train_one_epoch(model, loader, optimizer, scheduler, scaler, threshold=0.5):
    model.train()

    losses = []
    correct = 0
    total = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True).unsqueeze(1)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device_type, enabled=use_amp):
            logits = model(x)
            loss = F.binary_cross_entropy_with_logits(logits, y)

        # Training accuracy using P(real), because real=1 and fake=0.
        with torch.no_grad():
            prob_real = torch.sigmoid(logits)
            pred = (prob_real >= threshold).long()
            correct += (pred == y.long()).sum().item()
            total += y.numel()

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        # Match the referenced base code: decay once after every optimizer update.
        scheduler.step()

        losses.append(loss.item())

    train_loss = float(np.mean(losses))
    train_acc = correct / total

    return train_loss, train_acc

# ============================================================
# 9) Per-seed output directories and hyperparameter logging.
# No model-saving directory/path is created in this version.
# ============================================================


def create_output_dirs(project_dir: str, seed: int) -> dict:
    """Create the Multi-Stack ELA seed_{seed}/{logs,graphs} layout
    and return every non-model output path this run needs."""
    seed_dir = os.path.join(project_dir, f"seed_{seed}")
    logs_dir = os.path.join(seed_dir, "logs")
    graphs_dir = os.path.join(seed_dir, "graphs")

    for d in (logs_dir, graphs_dir):
        os.makedirs(d, exist_ok=True)

    return {
        "seed_dir": seed_dir,
        "logs_dir": logs_dir,
        "graphs_dir": graphs_dir,
        "epoch_log_path": os.path.join(logs_dir, "epoch_log.txt"),
        "hyperparameters_log_path": os.path.join(logs_dir, "hyperparameters_log.txt"),
        "training_curves_path": os.path.join(graphs_dir, "training_curves.png"),
        "confusion_matrix_path": os.path.join(graphs_dir, "confusion_matrix.png"),
    }


def write_hyperparameters_log(path: str, seed: int) -> None:
    """Write every hyperparameter used for this seed's run to its own log file."""
    with open(path, "w") as f:
        f.write("Multi-stack ELA (stacked multi-quality ELA volume) fixed-threshold run - Hyperparameters\n")
        f.write("=" * 70 + "\n")
        f.write(f"seed={seed}\n")
        f.write(f"device={device_type}\n")
        f.write(f"use_amp={use_amp}\n")
        f.write(f"cudnn_benchmark={torch.backends.cudnn.benchmark}\n")
        f.write(f"cudnn_deterministic={torch.backends.cudnn.deterministic}\n")
        f.write(f"img_size={IMG_SIZE}\n")
        f.write(f"ela_qualities={ELA_QUALITIES}\n")
        f.write(f"num_ela_channels={NUM_ELA_CHANNELS}\n")
        f.write(f"ela_scale={ELA_SCALE}\n")
        f.write(f"batch_size={BATCH_SIZE}\n")
        f.write(f"epochs={EPOCHS}\n")
        f.write(f"num_workers={NUM_WORKERS}\n")
        f.write(f"fixed_threshold={FIXED_THRESHOLD}\n")
        # Optimizer is intentionally retained from the Multi-Stack script.
        f.write("optimizer=Adam\n")
        f.write(f"learning_rate={LEARNING_RATE}\n")
        f.write(f"learning_rate_decay={LEARNING_RATE_DECAY}\n")
        f.write("scheduler=PaperLearningRateDecay, stepped after every optimizer update\n")
        f.write("pipeline_order=raw image -> stacked multi-quality ELA volume -> resize each channel -> custom CNN\n")
        f.write("augmentation=none\n")
        f.write("label_mapping=real:1, fake:0\n")
        f.write("output_meaning=sigmoid(logits) = P(real)\n")
        f.write("model_selection_rule=best validation accuracy only (passive test never used)\n")

# ============================================================
# 10) Build datasets/loaders and model/optimizer/scheduler for a given seed.
# ============================================================


def build_dataloaders(seed: int):

    def seed_worker(worker_id):
        worker_seed = seed + worker_id
        np.random.seed(worker_seed)
        random.seed(worker_seed)

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_ds = RealFakeDataset(
        DATA_ROOT,
        "train",
        img_size=IMG_SIZE,
        ela_qualities=ELA_QUALITIES,
        use_ela=True,
        ela_scale=ELA_SCALE,
        shuffle_samples=True,
        seed=seed,
    )

    val_ds = RealFakeDataset(
        DATA_ROOT,
        "valid",
        img_size=IMG_SIZE,
        ela_qualities=ELA_QUALITIES,
        use_ela=True,
        ela_scale=ELA_SCALE,
        shuffle_samples=False,
        seed=seed,
    )

    test_ds = RealFakeDataset(
        DATA_ROOT,
        "test",
        img_size=IMG_SIZE,
        ela_qualities=ELA_QUALITIES,
        use_ela=True,
        ela_scale=ELA_SCALE,
        shuffle_samples=False,
        seed=seed,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=use_amp,
        worker_init_fn=seed_worker,
        generator=generator,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=use_amp,
        worker_init_fn=seed_worker,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=use_amp,
        worker_init_fn=seed_worker,
    )

    print("Train samples:", len(train_ds))
    print("Validation samples:", len(val_ds))
    print("Test samples:", len(test_ds))
    print("Train dataset list shuffled:", True)
    print("Train DataLoader shuffle:", True)

    return train_loader, val_loader, test_loader


class PaperLearningRateDecay:

    def __init__(self, optimizer, initial_lr: float, decay: float):
        self.optimizer = optimizer
        self.initial_lr = initial_lr
        self.decay = decay
        self.step_count = 0

    def step(self):
        self.step_count += 1
        lr = self.initial_lr / (1.0 + self.decay * self.step_count)
        for group in self.optimizer.param_groups:
            group["lr"] = lr


def build_model_and_optimizer(device: str):
    """Keep the Multi-Stack model/Adam optimizer and apply the referenced LR decay."""
    model = CNN(in_channels=NUM_ELA_CHANNELS).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    scheduler = PaperLearningRateDecay(
        optimizer,
        initial_lr=LEARNING_RATE,
        decay=LEARNING_RATE_DECAY,
    )

    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    return model, optimizer, scheduler, scaler

# ============================================================
# 11) Full train + validate + passively-test run for ONE seed.
# ============================================================


def run_single_seed(seed: int) -> dict:
    print("\n" + "#" * 80)
    print(f"# STARTING RUN FOR SEED = {seed}")
    print("#" * 80)

    # ---- reproducibility ----
    seed_everything(seed)
    print("Seed:", seed)
    print("Device:", device)
    print("cuDNN benchmark:", torch.backends.cudnn.benchmark)
    print("cuDNN deterministic:", torch.backends.cudnn.deterministic)

    # ---- output locations for this seed ----
    paths = create_output_dirs(PROJECT_DIR, seed)
    write_hyperparameters_log(paths["hyperparameters_log_path"], seed)
    print("Hyperparameters log saved to:", paths["hyperparameters_log_path"])

    # ---- data ----
    train_loader, val_loader, test_loader = build_dataloaders(seed)

    # ---- model/optimizer/scheduler ----
    model, optimizer, scheduler, scaler = build_model_and_optimizer(device)

    best_val_acc = -1.0
    best_epoch = None
    best_state = None
    history = []

    # ---- epoch log file header ----
    with open(paths["epoch_log_path"], "w") as f:
        f.write("Multi-stack ELA (stacked multi-quality ELA volume) fixed-threshold run\n")
        f.write(
            f"seed={seed}, img_size={IMG_SIZE}, ela_qualities={ELA_QUALITIES}, "
            f"threshold={FIXED_THRESHOLD}, pipeline=multi-stack ELA before resize\n"
        )
        f.write(
            f"Learning-rate decay: lr_t = {LEARNING_RATE}/"
            f"(1 + {LEARNING_RATE_DECAY} * update_step), stepped after each optimizer update.\n"
        )
        f.write("Label mapping: real=1, fake=0; sigmoid(logits)=P(real).\n")
        f.write("Test metrics are passive only and are not used for model selection.\n\n")

    # ---- train / validate / passively test, every epoch ----
    for epoch in range(1, EPOCHS + 1):
        start_time = time.time()
        started_at = datetime.fromtimestamp(start_time, SRI_LANKA_TZ).strftime("%Y-%m-%d %H:%M:%S")
        print(f"\nEpoch {epoch} started at: {started_at}")

        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            scaler,
            threshold=FIXED_THRESHOLD,
        )

        y_val, p_val = collect_probs(model, val_loader)
        val_metrics = compute_metrics(
            y_val,
            p_val,
            threshold=FIXED_THRESHOLD,
        )

        current_lr = optimizer.param_groups[0]["lr"]

        y_test_epoch, p_test_epoch = collect_probs(model, test_loader)
        test_metrics_epoch = compute_metrics(
            y_test_epoch,
            p_test_epoch,
            threshold=FIXED_THRESHOLD,
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "lr": current_lr,

            "val_acc": val_metrics["acc"],
            "val_precision_fake": val_metrics["precision_fake"],
            "val_recall_fake": val_metrics["recall_fake"],
            "val_f1_fake": val_metrics["f1_fake"],
            "val_auc": val_metrics["roc_auc"],

            "test_acc_passive": test_metrics_epoch["acc"],
            "test_precision_fake_passive": test_metrics_epoch["precision_fake"],
            "test_recall_fake_passive": test_metrics_epoch["recall_fake"],
            "test_f1_fake_passive": test_metrics_epoch["f1_fake"],
            "test_auc_passive": test_metrics_epoch["roc_auc"],
        })

        end_time = time.time()
        completed_at = datetime.fromtimestamp(end_time, SRI_LANKA_TZ).strftime("%Y-%m-%d %H:%M:%S")
        total_seconds = int(end_time - start_time)
        hours = total_seconds // 3600
        minutes = (total_seconds % 3600) // 60
        seconds = total_seconds % 60
        time_line = (
            f"epoch={epoch:02d} | "
            f"started_at={started_at} | "
            f"completed_at={completed_at} | "
            f"epoch_time={hours}h {minutes}m {seconds}s"
        )
        print(f"Epoch {epoch} completed at: {completed_at}")
        print(f"Total time Epoch {epoch}: {hours}h {minutes}m {seconds}s")

        # print ALL required details for this epoch
        print_epoch_details(
            epoch, EPOCHS, train_loss, train_acc, val_metrics, test_metrics_epoch, current_lr
        )

        log_line = metrics_to_log_line(epoch, train_loss, train_acc, val_metrics, test_metrics_epoch)
        log_line = log_line + f" | lr={current_lr:.8f}"
        with open(paths["epoch_log_path"], "a") as f:
            f.write(log_line + "\n")
            f.write(time_line + "\n\n")

        # Keep the best checkpoint in memory using validation accuracy ONLY.
        if val_metrics["acc"] > best_val_acc:
            best_val_acc = val_metrics["acc"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    print(f"\n[seed {seed}] Training finished.")
    print(f"[seed {seed}] Best epoch selected by validation accuracy only:", best_epoch)
    print(f"[seed {seed}] Best validation accuracy:", f"{best_val_acc:.4f}")
    print(f"[seed {seed}] Epoch log saved to:", paths["epoch_log_path"])

    # ---- load best-validation checkpoint from memory and compute final val/test metrics ----
    if best_state is None:
        raise RuntimeError("No best model state was retained in memory. Check training loop.")

    model.load_state_dict(best_state)

    print(f"\n[seed {seed}] Loaded best-validation checkpoint from memory.")
    print(f"[seed {seed}] Best epoch:", best_epoch)
    print(f"[seed {seed}] Best validation accuracy during training:", f"{best_val_acc:.4f}")

    y_val, p_val = collect_probs(model, val_loader)
    val_metrics_fixed = compute_metrics(
        y_val,
        p_val,
        threshold=FIXED_THRESHOLD,
    )

    y_test, p_test = collect_probs(model, test_loader)
    test_metrics = compute_metrics(
        y_test,
        p_test,
        threshold=FIXED_THRESHOLD,
    )

    print_metric_block(
        f"[seed {seed}] FINAL VALIDATION - best-validation checkpoint, multi-stack ELA before resize, fixed threshold=0.5",
        val_metrics_fixed,
    )

    print_metric_block(
        f"[seed {seed}] FINAL/BEST TEST - test result of best-validation checkpoint, multi-stack ELA before resize, fixed threshold=0.5",
        test_metrics,
    )

    # ---- plot curves and final/best confusion matrix (saved to file only) ----
    save_training_curves(history, best_epoch, paths["training_curves_path"])
    print(f"[seed {seed}] Training curves saved to:", paths["training_curves_path"])

    save_confusion_matrix_plot(
        test_metrics["cm"],
        title=f"[seed {seed}] Final/Best Test Confusion Matrix\n(best-validation checkpoint; threshold=0.5)",
        save_path=paths["confusion_matrix_path"],
    )
    print(f"[seed {seed}] Confusion matrix plot saved to:", paths["confusion_matrix_path"])

    return {
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "val_metrics_fixed": val_metrics_fixed,
        "test_metrics": test_metrics,
        "paths": paths,
    }

# ============================================================
# 12) Main execution: run the full pipeline for every seed in SEEDS.
# ============================================================

all_seed_summaries = []

for seed in SEEDS:
    summary = run_single_seed(seed)
    all_seed_summaries.append(summary)

print("\n" + "=" * 80)
print("ALL SEEDS FINISHED")
print("=" * 80)
for s in all_seed_summaries:
    vm = s["val_metrics_fixed"]
    tm = s["test_metrics"]
    print(
        f"seed={s['seed']:02d} | best_epoch={s['best_epoch']:02d} | "
        f"best_val_acc={s['best_val_acc']:.6f} | "
        f"final_val_auc={vm['roc_auc']:.6f} | "
        f"final_test_acc={tm['acc']:.6f} | "
        f"final_test_auc={tm['roc_auc']:.6f} | "
        f"outputs_dir={s['paths']['seed_dir']}"
    )
