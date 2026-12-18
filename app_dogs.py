"""Веб-сервис: находит собак на фото, рисует рамки и определяет породу."""

import base64
from io import BytesIO
import os
from pathlib import Path

import uvicorn
from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageStat
from PIL.Image import open as open_image

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_OFFLINE", "true")


import torch
from ultralytics import YOLO
from ultralytics.engine.results import Boxes

# Размер входа при проверке. Модель обучена на 512, но на бытовых кадрах
# вход 448 устойчивее: собака занимает разную часть кадра, и небольшое
# уменьшение не даёт потереться деталям морды.
IMAGE_SIZE = 448

# Ориентировочные признаки взрослых собак по стандартам пород.
BREED_TRAITS = {
    "Pekingese": {"height": "15–23 см", "weight": "3–6 кг"},
    "Japanese chin": {"height": "20–27 см", "weight": "2–4 кг"},
    "Tibetan spaniel": {"height": "24–30 см", "weight": "4–7 кг"},
}

# Прогноз для щенка: та же порода, но рост и вес ещё не достигли взрослых.
PUPPY_TRAITS = {
    "Pekingese": {"height": "12–18 см", "weight": "1,5–3 кг"},
    "Japanese chin": {"height": "15–20 см", "weight": "1–2 кг"},
    "Tibetan spaniel": {"height": "18–24 см", "weight": "2–4 кг"},
}

AGE_HEAD = ROOT / "weights" / "age_best.pt"
AGE_BACKUP = ROOT / "weights" / "age_best_prev.pt"
AGE_SIZE = 224
AGE_THRESHOLD = 0.45


def _load_age_models():
    """Два набора весов YOLO26n-cls: их оценки возраста усредняются."""
    models = []
    for path in (AGE_HEAD, AGE_BACKUP):
        if not path.exists():
            continue
        try:
            models.append(YOLO(str(path)))
        except Exception:
            continue
    return models


def _puppy_index(model):
    names = model.names
    if isinstance(names, dict):
        items = names.items()
    else:
        items = enumerate(names)
    for index, name in items:
        if str(name).lower() == "puppy":
            return int(index)
    return 1

# Цвета рамок совпадают с цветами пород в интерфейсе.
BREED_COLORS = {
    "Pekingese": (217, 119, 6),
    "Japanese chin": (190, 18, 60),
    "Tibetan spaniel": (15, 118, 110),
}
FALLBACK_COLOR = (120, 113, 108)


def _iou(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _cover(a, b):
    """Доля пересечения от меньшей рамки и отношение площадей."""
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    smaller, larger = min(area_a, area_b), max(area_a, area_b)
    if smaller <= 0 or larger <= 0:
        return 0.0, 0.0
    return inter / smaller, larger / smaller


def _dedupe(xyxy, conf, threshold=0.6):
    """Убирает почти одинаковые рамки и рамки-«группы» на одной собаке.

    Сравниваем рамки независимо от класса: иначе на одной собаке
    остаются рамки двух похожих пород. Если менее уверенная рамка почти
    целиком лежит внутри другой или содержит её с большим запасом по
    площади, это дубль или общая рамка на нескольких собаках.
    """
    if len(xyxy) == 0:
        return []
    order = conf.argsort()[::-1]
    keep = []
    for index in order:
        duplicate = False
        for kept in keep:
            if _iou(xyxy[index], xyxy[kept]) > threshold:
                duplicate = True
                break
            a, b = xyxy[index], xyxy[kept]
            area_a = (a[2] - a[0]) * (a[3] - a[1])
            area_b = (b[2] - b[0]) * (b[3] - b[1])
            coverage, _ = _cover(a, b)
            # Отбрасываем только менее уверенную общую рамку, которая
            # охватывает уже найденную собаку с большим запасом.
            if coverage >= 0.8 and area_a >= 1.4 * area_b:
                duplicate = True
                break
        if not duplicate:
            keep.append(int(index))
    return keep


def _combine(image, first, mirrored):
    """Склеивает находки прямого и зеркального прохода."""
    boxes = torch.cat([first.boxes.data, mirrored.boxes.data])
    from_mirror = len(first.boxes)
    boxes[from_mirror:, 0] = image.width - boxes[from_mirror:, 0]
    boxes[from_mirror:, 2] = image.width - boxes[from_mirror:, 2]
    boxes[from_mirror:, [0, 2]] = boxes[from_mirror:, [2, 0]].clone()
    keep = _dedupe(boxes[:, :4].numpy(), boxes[:, 4].numpy())
    return boxes[keep]


def _is_textured(image, box, min_std=8.0):
    """Отсекает рамки на почти однотонном фоне (пустой кадр, лист бумаги)."""
    x1, y1, x2, y2 = (int(round(float(value))) for value in box)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(image.width, x2), min(image.height, y2)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return False
    patch = image.crop((x1, y1, x2, y2)).convert("L")
    return ImageStat.Stat(patch).stddev[0] >= min_std


def _age(models, image, box):
    """Возвращает «щенок» или «взрослая» и уверенность в этом ответе."""
    if not models:
        return "—", 0.0
    x1, y1, x2, y2 = (float(value) for value in box)
    width, height = x2 - x1, y2 - y1
    x1, y1 = max(0, x1 - 0.08 * width), max(0, y1 - 0.08 * height)
    x2 = min(image.width, x2 + 0.08 * width)
    y2 = min(image.height, y2 + 0.08 * height)
    if x2 - x1 < 16 or y2 - y1 < 16:
        return "—", 0.0
    patch = image.crop((int(x1), int(y1), int(x2), int(y2)))
    values = []
    for model in models:
        result = model.predict(
            patch, imgsz=AGE_SIZE, device="cpu", verbose=False
        )[0]
        values.append(float(result.probs.data[_puppy_index(model)]))
    puppy = sum(values) / len(values)
    if puppy >= AGE_THRESHOLD:
        return "щенок", puppy
    return "взрослая", 1.0 - puppy


def _annotate(image, boxes, names):
    """Рисует рамки цветом породы и подписывает уверенность."""
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    width, height = canvas.size
    scale = min(width, height)
    line = max(3, round(scale * 0.0035))
    font = ImageFont.load_default(size=max(18, round(scale * 0.035)))
    pad = max(4, round(scale * 0.007))

    for row in boxes:
        x1, y1, x2, y2, score, class_id = (float(value) for value in row)
        name = names.get(int(class_id), f"class_{int(class_id)}")
        color = BREED_COLORS.get(name, FALLBACK_COLOR)
        x1, y1 = max(0, round(x1)), max(0, round(y1))
        x2, y2 = min(width - 1, round(x2)), min(height - 1, round(y2))
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line)

        label = f"{name} {score:.2f}"
        left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
        text_w, text_h = right - left, bottom - top
        box_w = text_w + pad * 2
        box_h = text_h + pad * 2
        label_x = min(x1, max(0, width - box_w - 1))
        label_y = y1 - box_h - 2
        if label_y < 0:
            label_y = y1 + 2
        draw.rectangle(
            [label_x, label_y, label_x + box_w, label_y + box_h], fill=color
        )
        draw.text(
            (label_x + pad - left, label_y + pad - top),
            label,
            font=font,
            fill="white",
        )

    return canvas


def create_app(weights):
    # Загружаем модели один раз при запуске сервера.
    model = YOLO(str(weights))
    age_models = _load_age_models()
    app = FastAPI(title="Детектирование собак и классификация пород")

    @app.api_route("/", methods=["GET", "HEAD"])
    def home():
        return FileResponse(ROOT / "templates" / "dogs.html")

    @app.post("/detect")
    def detect(
        photo: bytes = Body(media_type="application/octet-stream"),
        confidence: float = Query(0.05, ge=0.01, le=1),
    ):
        # Читаем фотографию, учитывая поворот из её метаданных.
        try:
            with open_image(BytesIO(photo), formats=("JPEG", "PNG")) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
        except (OSError, ValueError, Image.DecompressionBombError):
            raise HTTPException(
                400, "Не удалось открыть фото. Выберите JPG или PNG."
            ) from None

        def predict(picture, threshold):
            return model.predict(
                picture, conf=threshold, imgsz=IMAGE_SIZE, device="cpu", verbose=False
            )[0]

        # Порода не должна зависеть от того, с какой стороны сделан снимок.
        # Второй проход по отражённой копии повышает устойчивость на малом
        # наборе; рамки возвращаются в координаты исходного фото, а затем
        # почти одинаковые находки склеиваются.
        first = predict(image, confidence)
        mirrored = predict(ImageOps.mirror(image), confidence)
        boxes = _combine(image, first, mirrored)

        # Низкий порог на полном кадре иногда теряет породу: собака в
        # шлейке на снегу занимает мало места, и морда теряет детали.
        # Тогда находим собаку с запасом по порогу, вырезаем её и проверяем
        # фрагмент ещё раз, в том числе зеркально. Рамка остаётся общей,
        # а порода и уверенность берутся из увеличенного фрагмента.
        if len(boxes) == 0 and confidence > 0.03:
            probe_first = predict(image, 0.03)
            probe_mirror = predict(ImageOps.mirror(image), 0.03)
            probe = _combine(image, probe_first, probe_mirror)
            if len(probe) > 0:
                best = probe[int(probe[:, 4].argmax())]
                x1, y1, x2, y2 = (int(round(float(value))) for value in best[:4])
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(image.width, x2), min(image.height, y2)
                if x2 - x1 >= 32 and y2 - y1 >= 32:
                    crop = image.crop((x1, y1, x2, y2))
                    crop_first = predict(crop, confidence)
                    crop_mirror = predict(ImageOps.mirror(crop), confidence)
                    found = _combine(crop, crop_first, crop_mirror)
                    if len(found) > 0:
                        refined = found[int(found[:, 4].argmax())]
                        boxes = torch.tensor(
                            [[x1, y1, x2, y2, refined[4], refined[5]]]
                        )

        # Пустой или почти однотонный кадр не должен давать «собаку»:
        # проверяем, что внутри рамки есть заметный перепад яркости.
        if len(boxes) > 0:
            keep = [
                index
                for index, row in enumerate(boxes)
                if _is_textured(image, row[:4])
            ]
            boxes = boxes[keep] if keep else boxes[:0]

        # Рисуем всегда на исходном снимке, даже если рамки нашлись
        # только в зеркальном проходе или после кроп-проверки.
        result = first
        result.boxes = Boxes(boxes, result.orig_shape)

        names = getattr(model, "names", {}) or {}
        xyxy = result.boxes.xyxy.cpu().numpy()
        conf = result.boxes.conf.cpu().numpy()
        cls = result.boxes.cls.cpu().numpy()

        detections = []
        classes = {}
        frame_area = image.width * image.height
        for box, score, class_id in zip(xyxy, conf, cls):
            breed = names.get(int(class_id), f"class_{int(class_id)}")
            classes[breed] = classes.get(breed, 0) + 1
            width = int(round(box[2] - box[0]))
            height = int(round(box[3] - box[1]))
            age, age_confidence = _age(age_models, image, box)
            traits = (PUPPY_TRAITS if age == "щенок" else BREED_TRAITS).get(breed, {})
            detections.append(
                {
                    "breed": breed,
                    "confidence": round(float(score), 3),
                    "width": width,
                    "height": height,
                    "share": round(100 * width * height / frame_area, 1),
                    "age": age,
                    "age_confidence": round(age_confidence, 3),
                    "height_cm": traits.get("height", "—"),
                    "weight_kg": traits.get("weight", "—"),
                }
            )
        detections.sort(key=lambda item: item["confidence"], reverse=True)

        jpeg = BytesIO()
        _annotate(image, boxes, names).save(jpeg, format="JPEG", quality=92)

        return {
            "count": len(detections),
            "classes": classes,
            "detections": detections,
            "image": base64.b64encode(jpeg.getvalue()).decode("ascii"),
        }

    return app


WEIGHTS = ROOT / "weights" / "dog_best.pt"
if not WEIGHTS.exists():
    raise RuntimeError(f"Не найден файл весов: {WEIGHTS}")

# Приложение создаётся при импорте, поэтому его можно запускать стандартно:
# uvicorn app_dogs:app --host 0.0.0.0 --port $PORT
app = create_app(WEIGHTS)


if __name__ == "__main__":
    # Локальный запуск: python app_dogs.py. На хостинге используется
    # команда uvicorn app_dogs:app --host 0.0.0.0 --port $PORT.
    uvicorn.run(
        app,
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "8000")),
    )
