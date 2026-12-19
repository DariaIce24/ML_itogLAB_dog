"""Дообучает YOLO26n находить собак и относить их к трём породам."""

import argparse
import os
from pathlib import Path
from shutil import copy2, rmtree

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--quick",
        action="store_true",
        help="быстрый прогон: меньше вход, эпох и времени на проверку",
    )
    args = parser.parse_args()

    # Локальный режим Ultralytics без загрузки из сети.
    os.environ.setdefault("YOLO_OFFLINE", "true")
    from ultralytics import YOLO

    data = ROOT / "dataset" / "data.yaml"
    if not data.exists():
        raise SystemExit("Нет dataset/data.yaml. Проверьте папку dataset/.")

    weights = ROOT / "weights" / "yolo26n.pt"
    if not weights.exists():
        raise SystemExit(
            f"Нет {weights}. Положите предобученные веса YOLO26n в weights/."
        )

    # --quick дообучает готовую модель; полный прогон идёт от предобученной основы.
    start = weights
    if args.quick:
        deployed = ROOT / "weights" / "dog_best.pt"
        if deployed.exists():
            start = deployed
        epochs = 40
        patience = 12
        close_mosaic = 10
        mixup = 0.0
        lr0 = 0.003
        mosaic = 0.3
        warmup = 1.0
    else:
        epochs = 80
        patience = 80
        close_mosaic = 15
        mixup = 0.0
        lr0 = 0.01
        mosaic = 0.5
        warmup = 3.0

    # Вход обучения 512 px: так видны детали морды; сайт проверяет на 448 px.
    image_size = 512
    batch = 8
    settings = dict(
        data=str(data),
        imgsz=image_size,
        batch=batch,
        device="cpu",
        workers=0,
        cache=True,
        plots=False,
        project=str(ROOT / "runs"),
    )

    # Оставляем журнал только последнего запуска.
    for old in (ROOT / "runs").glob("dog_student*"):
        rmtree(old, ignore_errors=True)

    # Аугментации: разные ракурсы, фоны и освещение; cosine-график скорости обучения.
    model = YOLO(start)
    model.train(
        **settings,
        epochs=epochs,
        seed=42,
        optimizer="SGD",
        lr0=lr0,
        momentum=0.9,
        weight_decay=0.0005,
        warmup_epochs=warmup,
        cos_lr=True,
        patience=patience,
        mosaic=mosaic,
        close_mosaic=close_mosaic,
        mixup=mixup,
        scale=0.7,
        translate=0.2,
        fliplr=0.5,
        degrees=10.0,
        shear=2.0,
        perspective=0.0005,
        flipud=0.0,
        erasing=0.1,
        hsv_h=0.02,
        hsv_s=0.8,
        hsv_v=0.5,
        name="dog_student",
    )

    # Для сайта берём последнюю эпоху: на бытовых кадрах она увереннее.
    save_dir = Path(model.trainer.save_dir)
    chosen = model.trainer.last
    test = YOLO(chosen).val(
        **{**settings, "project": str(save_dir)},
        split="test",
        name="test_eval",
    )
    # Сохраняем веса в weights/, предыдущую модель — в резерв.
    target = ROOT / "weights" / "dog_best.pt"
    backup = ROOT / "weights" / "dog_best_prev.pt"
    if target.exists():
        copy2(target, backup)
    copy2(chosen, target)
    rmtree(save_dir / "weights", ignore_errors=True)
    # Удаляем служебные файлы обучения.
    rmtree(ROOT / "runs", ignore_errors=True)
    print(f"\nВеса для сайта: {target}")
    print(f"Резерв прежних весов: {backup}")
    print(f"mAP50 на test: {test.box.map50:.3f}")
    print(f"mAP50-95 на test: {test.box.map:.3f}")
