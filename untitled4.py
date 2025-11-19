



# Commented out IPython magic to ensure Python compatibility.
# %pip install lasio
# %pip install dlisio
import lasio
import glob
import os
import cv2
import matplotlib.pyplot as plt
from tqdm import tqdm
import numpy as np
import tensorflow as tf
from dlisio import dlis
import pandas as pd
import scipy

# to make this notebook's output stable across runs
np.random.seed(100)
tf.random.set_seed(100)
#print("torch version is ", torch.__version__)
print("pandas version is ", pd.__version__)
print("scipy version is ", scipy.__version__)
print("numpy version is ", np.__version__)
print("lasio version is ", lasio.__version__)

"""# Preparing the dataset"""
well_root = './'


import copy
import os
import random
import shutil
import zipfile
from math import atan2, cos, sin, sqrt, pi, log

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
from numpy import linalg as LA
from torch import optim, nn
from torch.utils.data import DataLoader, random_split
from torch.utils.data.dataset import Dataset
from torchvision import transforms
from tqdm import tqdm

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv_op = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv_op(x)

class DownSample(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = DoubleConv(in_channels, out_channels)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        down = self.conv(x)
        p = self.pool(down)

        return down, p

class UpSample(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels//2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        x = torch.cat([x1, x2], 1)
        return self.conv(x)

class UNet(nn.Module):
    def __init__(self, in_channels, num_classes):
        super().__init__()
        self.down_convolution_1 = DownSample(in_channels, 64)
        self.down_convolution_2 = DownSample(64, 128)
        self.down_convolution_3 = DownSample(128, 256)
        self.down_convolution_4 = DownSample(256, 512)

        self.bottle_neck = DoubleConv(512, 1024)

        self.up_convolution_1 = UpSample(1024, 512)
        self.up_convolution_2 = UpSample(512, 256)
        self.up_convolution_3 = UpSample(256, 128)
        self.up_convolution_4 = UpSample(128, 64)

        self.out = nn.Conv2d(in_channels=64, out_channels=num_classes, kernel_size=1)

    def forward(self, x):
        down_1, p1 = self.down_convolution_1(x)
        down_2, p2 = self.down_convolution_2(p1)
        down_3, p3 = self.down_convolution_3(p2)
        down_4, p4 = self.down_convolution_4(p3)

        b = self.bottle_neck(p4)

        up_1 = self.up_convolution_1(b, down_4)
        up_2 = self.up_convolution_2(up_1, down_3)
        up_3 = self.up_convolution_3(up_2, down_2)
        up_4 = self.up_convolution_4(up_3, down_1)

        out = self.out(up_4)
        return out

input_image = torch.rand((1,3,512,512))
model = UNet(3,10)
output = model(input_image)
print(output.size())
# You should get torch.Size([1, 10, 512, 512]) as a result

import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

class CarvanaDataset(Dataset):
    def __init__(self, root_path=f"{well_root}gen", limit=None):
        self.root_path = root_path
        self.limit = limit
        print(root_path)
        images_path = os.path.join(root_path, "images")
        masks_path = os.path.join(root_path, "masks")

        # Filter only .png files and sort to maintain order
        self.images = sorted(
            [os.path.join(images_path, f) for f in os.listdir(images_path) if f.endswith(".png")]
        )[:self.limit]
        self.masks = sorted(
            [os.path.join(masks_path, f) for f in os.listdir(masks_path) if f.endswith(".png")]
        )[:self.limit]

        self.transform = transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.ToTensor()
        ])

        if self.limit is None:
            self.limit = len(self.images)

    def __getitem__(self, index):
        img = Image.open(self.images[index]).convert("RGB")
        mask = Image.open(self.masks[index]).convert("L")  # grayscale for segmentation mask

        return self.transform(img), self.transform(mask)

    def __len__(self):
        return min(len(self.images), self.limit)

import torch
from torch.utils.data import random_split, DataLoader

DATASET_DIR = f'{well_root}gen'

train_dataset = CarvanaDataset(DATASET_DIR)

generator = torch.Generator().manual_seed(25)

train_size = int(0.8 * len(train_dataset))
test_val_size = len(train_dataset) - train_size

test_size = test_val_size // 2
val_size = test_val_size - test_size  # gives leftover to val

train_dataset, temp_dataset = random_split(train_dataset, [train_size, test_val_size], generator=generator)
test_dataset, val_dataset = random_split(temp_dataset, [test_size, val_size], generator=generator)

device = "cuda" if torch.cuda.is_available() else "cpu"

if device == "cuda":
    num_workers = torch.cuda.device_count() * 4
else:
    num_workers = 2  # safe fallback for CPU

batch_size = 8

train_loader = DataLoader(
    train_dataset, batch_size=batch_size, shuffle=True,
    num_workers=num_workers, pin_memory=False
)
val_loader = DataLoader(
    val_dataset, batch_size=batch_size, shuffle=False,
    num_workers=num_workers, pin_memory=False
)
test_loader = DataLoader(
    test_dataset, batch_size=batch_size, shuffle=False,
    num_workers=num_workers, pin_memory=False
)

images, masks = next(iter(train_loader))
print(images.shape, masks.shape)
print(f"Device: {device}")

LEARNING_RATE = 3e-4
BATCH_SIZE = 2

train_dataloader = DataLoader(dataset=train_dataset,
                              num_workers=num_workers, pin_memory=False,
                              batch_size=BATCH_SIZE,
                              shuffle=True)
val_dataloader = DataLoader(dataset=val_dataset,
                            num_workers=num_workers, pin_memory=False,
                            batch_size=BATCH_SIZE,
                            shuffle=True)

test_dataloader = DataLoader(dataset=test_dataset,
                            num_workers=num_workers, pin_memory=False,
                            batch_size=BATCH_SIZE,
                            shuffle=True)

model = UNet(in_channels=3, num_classes=1).to(device)
optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)
criterion = nn.BCEWithLogitsLoss()

def dice_coefficient(pred, target, epsilon=1e-6):
    pred = pred.detach()
    target = target.detach()
    pred = (pred > 0.5).float()

    intersection = (pred * target).sum()
    union = pred.sum() + target.sum()

    return (2 * intersection + epsilon) / (union + epsilon)

torch.cuda.empty_cache()

import torch
from tqdm import tqdm
import os

EPOCHS = 10
RESUME_FROM_CHECKPOINT = "best_model.pth"  # Set to None to start fresh, or path to checkpoint
START_EPOCH = 0  # Update this if resuming from a specific epoch

train_losses = []
train_dcs = []
val_losses = []
val_dcs = []

best_val_loss = float('inf')

# -------------------- LOAD CHECKPOINT --------------------
if RESUME_FROM_CHECKPOINT and os.path.exists(RESUME_FROM_CHECKPOINT):
    print(f"Loading checkpoint from {RESUME_FROM_CHECKPOINT}...")
    model.load_state_dict(torch.load(RESUME_FROM_CHECKPOINT, map_location=device))
    print("✔ Checkpoint loaded successfully!")

    # Optional: Load training history if you saved it
    # history = torch.load("training_history.pth")
    # train_losses = history['train_losses']
    # train_dcs = history['train_dcs']
    # val_losses = history['val_losses']
    # val_dcs = history['val_dcs']
    # best_val_loss = history['best_val_loss']
    # START_EPOCH = history['last_epoch'] + 1
else:
    print("Starting training from scratch...")

def dice_coefficient(pred, target, eps=1e-6):
    pred = (pred.detach() > 0.5).float()
    target = target.detach()

    intersection = (pred * target).sum()
    union = pred.sum() + target.sum()

    return (2 * intersection + eps) / (union + eps)


for epoch in range(START_EPOCH, START_EPOCH + EPOCHS):
    print(f"\n===== EPOCH {epoch+1}/{START_EPOCH + EPOCHS} =====")

    # -------------------- TRAIN --------------------
    model.train()
    train_running_loss = 0.0
    train_running_dc = 0.0

    for idx, (img, mask) in enumerate(tqdm(train_dataloader, desc="Training", leave=False)):
        img = img.float().to(device)
        mask = mask.float().to(device)

        optimizer.zero_grad()

        y_pred = model(img)
        loss = criterion(y_pred, mask)
        dc = dice_coefficient(y_pred, mask)

        loss.backward()
        optimizer.step()

        train_running_loss += loss.item()
        train_running_dc += dc.item()

        del img, mask, y_pred, loss, dc
        torch.cuda.empty_cache()

    train_loss = train_running_loss / (idx + 1)
    train_dc = train_running_dc / (idx + 1)

    train_losses.append(train_loss)
    train_dcs.append(train_dc)

    # -------------------- VALIDATION --------------------
    model.eval()
    val_running_loss = 0.0
    val_running_dc = 0.0

    with torch.no_grad():
        for idx, (img, mask) in enumerate(tqdm(val_dataloader, desc="Validation", leave=False)):
            img = img.float().to(device)
            mask = mask.float().to(device)

            y_pred = model(img)
            loss = criterion(y_pred, mask)
            dc = dice_coefficient(y_pred, mask)

            val_running_loss += loss.item()
            val_running_dc += dc.item()

            del img, mask, y_pred, loss, dc
            torch.cuda.empty_cache()

    val_loss = val_running_loss / (idx + 1)
    val_dc = val_running_dc / (idx + 1)

    val_losses.append(val_loss)
    val_dcs.append(val_dc)

    # -------------------- LOGGING --------------------
    print("-" * 40)
    print(f"Train Loss: {train_loss:.4f} | Train Dice: {train_dc:.4f}")
    print(f"Val   Loss: {val_loss:.4f} | Val   Dice: {val_dc:.4f}")
    print("-" * 40)

    # -------------------- SAVE BEST MODEL --------------------
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), "best_model.pth")
        print("✔ Saved new best model!")

    # -------------------- SAVE TRAINING HISTORY --------------------
    torch.save({
        'train_losses': train_losses,
        'train_dcs': train_dcs,
        'val_losses': val_losses,
        'val_dcs': val_dcs,
        'best_val_loss': best_val_loss,
        'last_epoch': epoch
    }, "training_history.pth")

# Final save (last epoch)
torch.save(model.state_dict(), "last_epoch.pth")
print("\n✔ Training complete. Best model saved as best_model.pth")

epochs_list = list(range(1, EPOCHS + 1))

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(epochs_list, train_losses, label='Training Loss')
plt.plot(epochs_list, val_losses, label='Validation Loss')
plt.xticks(ticks=list(range(1, EPOCHS + 1, 1)))
plt.title('Loss over epochs')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.grid()
plt.tight_layout()

plt.legend()


plt.subplot(1, 2, 2)
plt.plot(epochs_list, train_dcs, label='Training DICE')
plt.plot(epochs_list, val_dcs, label='Validation DICE')
plt.xticks(ticks=list(range(1, EPOCHS + 1, 1)))
plt.title('DICE Coefficient over epochs')
plt.xlabel('Epochs')
plt.ylabel('DICE')
plt.grid()
plt.legend()

plt.tight_layout()
plt.show()

def show_predictions_overlay(model, dataset, device, num_samples=20, checkpoint_path="best_model.pth"):
    """
    Display original images with predicted masks overlaid
    """
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    fig, axes = plt.subplots(num_samples, 4, figsize=(20, 5 * num_samples))

    if num_samples == 1:
        axes = axes.reshape(1, -1)

    with torch.no_grad():
        for i in range(num_samples):
            idx = np.random.randint(0, len(dataset))
            img, mask = dataset[idx]

            img_input = img.unsqueeze(0).to(device)
            pred = model(img_input)
            pred = torch.sigmoid(pred)
            pred_mask = (pred > 0.5).float()

            img_np = img.permute(1, 2, 0).cpu().numpy()
            mask_np = mask.squeeze().cpu().numpy()
            pred_np = pred_mask.squeeze().cpu().numpy()

            # Original Image
            axes[i, 0].imshow(img_np)
            axes[i, 0].set_title(f"Original Image {idx}")
            axes[i, 0].axis('off')

            # Ground Truth
            axes[i, 1].imshow(mask_np, cmap='gray')
            axes[i, 1].set_title("Ground Truth")
            axes[i, 1].axis('off')

            # Prediction
            axes[i, 2].imshow(pred_np, cmap='gray')
            axes[i, 2].set_title("Prediction")
            axes[i, 2].axis('off')

            # Overlay (prediction on original image)
            axes[i, 3].imshow(img_np)
            axes[i, 3].imshow(pred_np, cmap='Reds', alpha=0.5)  # Red overlay
            axes[i, 3].set_title("Prediction Overlay")
            axes[i, 3].axis('off')

    plt.tight_layout()
    plt.show()

# Usage
show_predictions_overlay(model, val_dataset, device, num_samples=5)

