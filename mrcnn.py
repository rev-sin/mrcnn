import os
import json
import numpy as np
from tqdm import tqdm

import torch
import torch.utils.data
from torch.utils.data import DataLoader
import torchvision
from torchvision.datasets import CocoDetection
import torchvision.transforms as T
from pycocotools import mask as maskUtils

# =========================
# CONFIG – CHANGE THESE
# =========================
TRAIN_IMG_DIR = r"C:\Users\revan\Desktop\fyp\coco_cityscapes1\train\images"
TRAIN_ANN_FILE = r"C:\Users\revan\Desktop\fyp\coco_cityscapes1\train\annotations.json"

VAL_IMG_DIR = r"C:\Users\revan\Desktop\fyp\coco_cityscapes1\val\images"
VAL_ANN_FILE = r"C:\Users\revan\Desktop\fyp\coco_cityscapes1\val\annotations.json"

NUM_EPOCHS = 10
BATCH_SIZE = 2
LR = 1e-4


# =========================
# DATASET WRAPPER
# =========================


class CityscapesCocoDataset(torch.utils.data.Dataset):
    """
    Wraps COCO-format Cityscapes to return:
      image: Tensor[C,H,W]
      target: dict(boxes, labels, masks, image_id, area, iscrowd)
    """

    def __init__(self, img_dir, ann_file, cat_id_map, transforms=None):
        self.coco_ds = CocoDetection(img_dir, ann_file)
        self.transforms = transforms
        self.cat_id_map = cat_id_map  # original_id -> contiguous_id

    def __len__(self):
        return len(self.coco_ds)

    def __getitem__(self, idx):
        img, anns = self.coco_ds[idx]  # img: PIL, anns: list[dict]

        # Filter annotations without bbox/segmentation
        anns = [a for a in anns if "bbox" in a and "segmentation" in a]

        boxes = []
        labels = []
        masks = []
        areas = []
        iscrowd = []

        for ann in anns:
            # bbox: [x,y,w,h] -> [xmin,ymin,xmax,ymax]
            x, y, w, h = ann["bbox"]
            if w <= 0 or h <= 0:
                continue
            xmin = x
            ymin = y
            xmax = x + w
            ymax = y + h

            boxes.append([xmin, ymin, xmax, ymax])

            # Map category_id to contiguous [1..num_classes-1]
            orig_cat = ann["category_id"]
            if orig_cat not in self.cat_id_map:
                continue
            labels.append(self.cat_id_map[orig_cat])

            # segmentation is RLE (from our conversion)
            seg = ann["segmentation"]
            rle = seg
            if isinstance(seg, list):
                # polygon -> RLE (shouldn't happen with our converter)
                rle = maskUtils.frPyObjects(seg, ann["height"], ann["width"])

            mask = maskUtils.decode(rle)  # HxW or HxWx1
            if mask.ndim == 3:
                mask = mask[:, :, 0]
            masks.append(mask.astype(np.uint8))

            areas.append(ann["area"])
            iscrowd.append(ann.get("iscrowd", 0))

        if len(boxes) == 0:
            # very rare, but handle gracefully: return empty target
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
            masks = torch.zeros((0, img.height, img.width), dtype=torch.uint8)
            areas = torch.zeros((0,), dtype=torch.float32)
            iscrowd = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)
            masks = torch.as_tensor(np.stack(masks, axis=0), dtype=torch.uint8)
            areas = torch.as_tensor(areas, dtype=torch.float32)
            iscrowd = torch.as_tensor(iscrowd, dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": labels,
            "masks": masks,
            "image_id": torch.tensor([idx]),
            "area": areas,
            "iscrowd": iscrowd,
        }

        if self.transforms is not None:
            img = self.transforms(img)

        return img, target


# =========================
# TRANSFORMS & COLLATE
# =========================


def get_train_transforms():
    return T.Compose(
        [
            T.ToTensor(),
            # You can add more augments (RandomHorizontalFlip, ColorJitter, etc.)
        ]
    )


def get_val_transforms():
    return T.Compose(
        [
            T.ToTensor(),
        ]
    )


def collate_fn(batch):
    return tuple(zip(*batch))


# =========================
# MODEL
# =========================


def get_model(num_classes):
    # Load COCO-pretrained Mask R-CNN
    model = torchvision.models.detection.maskrcnn_resnet50_fpn(weights="DEFAULT")

    # Replace box predictor
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = (
        torchvision.models.detection.faster_rcnn.FastRCNNPredictor(
            in_features, num_classes
        )
    )

    # Replace mask predictor
    in_channels = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = (
        torchvision.models.detection.mask_rcnn.MaskRCNNPredictor(
            in_channels, 256, num_classes
        )
    )

    return model


# =========================
# TRAINING LOOP
# =========================


def train():
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print("Using device:", device)

    # --- build category id map from train annotations ---
    with open(TRAIN_ANN_FILE, "r") as f:
        coco_json = json.load(f)
    cat_ids = sorted(cat["id"] for cat in coco_json["categories"])
    cat_id_map = {orig_id: idx + 1 for idx, orig_id in enumerate(cat_ids)}
    num_classes = len(cat_id_map) + 1  # +1 for background

    print("Number of classes (including background):", num_classes)

    # Datasets
    dataset_train = CityscapesCocoDataset(
        TRAIN_IMG_DIR,
        TRAIN_ANN_FILE,
        cat_id_map=cat_id_map,
        transforms=get_train_transforms(),
    )

    data_loader_train = DataLoader(
        dataset_train,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        collate_fn=collate_fn,
    )

    # Model
    model = get_model(num_classes)
    model.to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=1e-4)

    # Optional LR scheduler
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

    for epoch in range(NUM_EPOCHS):
        model.train()
        epoch_loss = 0.0

        pbar = tqdm(data_loader_train, desc=f"Epoch {epoch + 1}/{NUM_EPOCHS}")
        for images, targets in pbar:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
            loss_value = losses.item()
            epoch_loss += loss_value

            optimizer.zero_grad()
            losses.backward()
            optimizer.step()

            pbar.set_postfix(loss=loss_value)

        lr_scheduler.step()
        print(
            f"Epoch {epoch + 1} finished. Avg loss: {epoch_loss / len(data_loader_train):.4f}"
        )

        # Save checkpoint
        os.makedirs("checkpoints", exist_ok=True)
        torch.save(
            model.state_dict(), f"checkpoints/maskrcnn_cityscapes_epoch{epoch + 1}.pth"
        )

    print("Training complete!")


if __name__ == "__main__":
    train()
