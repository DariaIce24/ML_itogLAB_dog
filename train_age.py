"""Обучает классификатор возраста «щенок / взрослая» (YOLO26n-cls).

Кропы собак собираются из dataset/age/ и размеченных снимков основного
датасета в dataset/age_cls/, затем обучается модель YOLO26n-cls.
"""

import os
import random
import shutil
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_OFFLINE", "true")
from ultralytics import YOLO  # noqa: E402

AGE_ROOT = ROOT / "dataset" / "age"
CROPS = ROOT / "dataset" / "age_cls"
DETECTOR = ROOT / "weights" / "dog_best.pt"
BASE = ROOT / "weights" / "yolo26n-cls.pt"
HEAD = ROOT / "weights" / "age_best.pt"
PREV = ROOT / "weights" / "age_best_prev.pt"
SIZE = 224
SEED = 42
EPOCHS = 40
BATCH = 16
VAL_SHARE = 0.25

# Снимки, где в кадре есть щенок, в основной выборке не участвуют:
# иначе взрослые кропы получат неверную метку.
SKIP = {"new_chin_05", "new_pek_12"}


def crop_box(picture, box):
    """Вырезает собаку с небольшим полем, как это делает сайт при проверке."""
    x1, y1, x2, y2 = (float(value) for value in box)
    width, height = x2 - x1, y2 - y1
    x1, y1 = max(0, x1 - 0.08 * width), max(0, y1 - 0.08 * height)
    x2 = min(picture.width, x2 + 0.08 * width)
    y2 = min(picture.height, y2 + 0.08 * height)
    return picture.crop((int(x1), int(y1), int(x2), int(y2)))


def detect_patch(detector, picture):
    """Берёт самую крупную находку на фото или всё фото, если собак нет."""
    result = detector.predict(
        picture, conf=0.05, imgsz=448, device="cpu", verbose=False
    )[0]
    boxes = result.boxes.xyxy
    if len(boxes):
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        return crop_box(picture, boxes[int(area.argmax())])
    return picture


def downloaded_crops(detector):
    """Фото щенков и взрослых, найденные для обучения возраста."""
    items = []
    for label, folder in ((0, AGE_ROOT / "adult"), (1, AGE_ROOT / "puppy")):
        for path in sorted(folder.rglob("*.jpg")):
            picture = Image.open(path).convert("RGB")
            source = str(path.relative_to(AGE_ROOT))
            items.append(
                (detect_patch(detector, picture), label, source, path.stem)
            )
    return items


def local_crops():
    """Взрослые собаки основного датасета: те же бытовые кадры, что на сайте."""
    items = []
    for split in ("train", "val", "test"):
        images = ROOT / "dataset" / "images" / split
        labels = ROOT / "dataset" / "labels" / split
        for path in sorted(images.iterdir()):
            if path.stem in SKIP:
                continue
            label_path = labels / (path.stem + ".txt")
            if not label_path.exists():
                continue
            picture = Image.open(path).convert("RGB")
            for number, row in enumerate(label_path.read_text().splitlines()):
                if not row.strip():
                    continue
                _, cx, cy, width, height = (float(value) for value in row.split())
                box = (
                    (cx - width / 2) * picture.width,
                    (cy - height / 2) * picture.height,
                    (cx + width / 2) * picture.width,
                    (cy + height / 2) * picture.height,
                )
                items.append(
                    (
                        crop_box(picture, box),
                        0,
                        f"local/{path.stem}",
                        f"{path.stem}_{number}",
                    )
                )
    return items


def split_items(items):
    """Делит по источникам: кропы одного снимка не попадают в обе выборки."""
    train, val = [], []
    for label in (0, 1):
        group = [item for item in items if item[1] == label]
        sources = {}
        for item in group:
            sources.setdefault(item[2], []).append(item)
        keys = list(sources)
        random.shuffle(keys)
        cut = max(1, int(len(keys) * (1.0 - VAL_SHARE)))
        for key in keys[:cut]:
            train += sources[key]
        for key in keys[cut:]:
            val += sources[key]
    return train, val


def write_crops(items, folder):
    for number, (picture, label, _, _name) in enumerate(items):
        target = folder / ("puppy" if label == 1 else "adult")
        target.mkdir(parents=True, exist_ok=True)
        picture.convert("RGB").resize((320, 320)).save(
            target / f"{number:04d}.jpg", quality=92
        )


def report(model):
    """Показывает accuracy и полноту по каждому классу на проверке."""
    result = model.val(
        data=str(CROPS),
        split="val",
        imgsz=SIZE,
        device="cpu",
        verbose=False,
        project=str(ROOT / "runs"),
        name="age_cls_val",
        exist_ok=True,
    )
    names = model.names
    matrix = result.confusion_matrix.matrix
    print("val top1:", round(float(result.top1), 3))
    for index, name in names.items():
        total = float(matrix[index].sum())
        correct = float(matrix[index, index])
        print(f"  {name}: {int(correct)}/{int(total)}")
    return float(result.top1)


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)

    if not BASE.exists():
        raise SystemExit(f"Нет предобученной основы: {BASE}")

    # 1. Загружаем детектор и собираем кропы собак.
    detector = YOLO(str(DETECTOR))
    detector.model.eval()
    items = downloaded_crops(detector) + local_crops()

    # 2. Делим кропы по источникам, чтобы фото не попало в обе выборки.
    train_items, val_items = split_items(items)
    print("train", len(train_items), "val", len(val_items))
    if CROPS.exists():
        shutil.rmtree(CROPS)
    write_crops(train_items, CROPS / "train")
    write_crops(val_items, CROPS / "val")

    # 3. Обучаем классификатор YOLO26n-cls на кропах.
    model = YOLO(str(BASE))
    model.train(
        data=str(CROPS),
        epochs=EPOCHS,
        imgsz=SIZE,
        batch=BATCH,
        device="cpu",
        workers=0,
        project=str(ROOT / "runs"),
        name="age_cls",
        exist_ok=True,
        seed=SEED,
        pretrained=True,
        optimizer="AdamW",
        lr0=0.002,
        lrf=0.01,
        weight_decay=0.0005,
        patience=12,
        warmup_epochs=3,
        cos_lr=True,
        verbose=False,
    )

    # 4. Проверяем на val и сохраняем веса с резервом.
    best = ROOT / "runs" / "age_cls" / "weights" / "best.pt"
    trained = YOLO(str(best))
    report(trained)
    if HEAD.exists() and PREV != HEAD:
        shutil.copyfile(HEAD, PREV)
    shutil.copyfile(best, HEAD)
    print("saved", HEAD, HEAD.stat().st_size)

    # Служебные копии нужны только во время обучения.
    shutil.rmtree(CROPS, ignore_errors=True)
    for extra in ("age_cls", "age_cls_val", "classify"):
        shutil.rmtree(ROOT / "runs" / extra, ignore_errors=True)
    try:
        (ROOT / "runs").rmdir()
    except OSError:
        pass


if __name__ == "__main__":
    main()
