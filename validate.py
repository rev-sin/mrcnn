import torch
from torch.utils.data import DataLoader
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from mrcnn import (
    CityscapesCocoDataset,
    get_val_transforms,
    collate_fn,
    get_model,
)

VAL_IMG_DIR = "/mnt/c/Users/revan/Desktop/fyp/coco_cityscapes1/val/images"
VAL_ANN_FILE = "/mnt/c/Users/revan/Desktop/fyp/coco_cityscapes1/val/annotations.json"
MODEL_CHECKPOINT = "checkpoints/maskrcnn_cityscapes_epoch10.pth"
BATCH_SIZE = 2


def evaluate():
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print("Using device:", device)

    coco_val = COCO(VAL_ANN_FILE)
    cat_ids = sorted(cat["id"] for cat in coco_val.loadCats(coco_val.getCatIds()))
    cat_id_map = {orig_id: idx + 1 for idx, orig_id in enumerate(cat_ids)}
    num_classes = len(cat_id_map) + 1

    dataset_val = CityscapesCocoDataset(
        VAL_IMG_DIR, VAL_ANN_FILE, cat_id_map, transforms=get_val_transforms()
    )
    data_loader_val = DataLoader(
        dataset_val, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn
    )

    model = get_model(num_classes)
    model.load_state_dict(torch.load(MODEL_CHECKPOINT, map_location=device))
    model.to(device)
    model.eval()

    results = []
    img_ids = []

    with torch.no_grad():
        for images, targets in data_loader_val:
            if len(images) == 0:
                continue
            images = [img.to(device) for img in images]
            outputs = model(images)
            for t, o in zip(targets, outputs):
                img_id = int(t["image_id"].item())
                img_ids.append(img_id)
                for box, label, score, mask in zip(
                    o["boxes"], o["labels"], o["scores"], o["masks"]
                ):
                    x1, y1, x2, y2 = box.tolist()
                    w, h = x2 - x1, y2 - y1
                    rle = mask[0].cpu().numpy()
                    rle = (rle > 0.5).astype("uint8")
                    results.append(
                        {
                            "image_id": img_id,
                            "category_id": int(label.item()),
                            "bbox": [x1, y1, w, h],
                            "score": float(score.item()),
                            "segmentation": rle.tolist(),  # optional: convert RLE to polygons if needed
                        }
                    )

    import json

    with open("val_results.json", "w") as f:
        json.dump(results, f)

    coco_dt = coco_val.loadRes("val_results.json")
    coco_eval = COCOeval(coco_val, coco_dt, iouType="segm")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()


if __name__ == "__main__":
    evaluate()
