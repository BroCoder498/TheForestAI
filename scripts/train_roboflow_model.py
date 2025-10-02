import ultralytics
from ultralytics import YOLO
import torch
import os
from pathlib import Path

def train_roboflow_model():
    """
    Обучение модели на данных из Roboflow
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Используем устройство: {device}")
    
    # Загружаем предобученную модель
    model = YOLO('yolov8s.pt')  # Используем small версию для лучшего качества
    
    # Обучаем модель
    results = model.train(
        data='roboflow_data.yaml',
        epochs=100,  # Больше эпох для лучшего результата
        imgsz=640,
        batch=8,
        device=device,
        patience=20,
        save=True,
        cache=True,
        workers=4,
        lr0=0.01,
        warmup_epochs=5,
        # Дополнительные параметры для улучшения качества
        augment=True,
        mosaic=1.0,
        mixup=0.1,
        copy_paste=0.1,
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        shear=2.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4
    )
    
    print("Обучение завершено!")
    print(f"Лучшая модель сохранена в: runs/detect/train/weights/best.pt")
    
    return model

def validate_model():
    """
    Валидация обученной модели
    """
    model = YOLO('runs/detect/train/weights/best.pt')
    results = model.val()
    
    print(f"mAP50: {results.box.map50}")
    print(f"mAP50-95: {results.box.map}")
    
    return results

if __name__ == "__main__":
    print("Начинаем обучение модели на данных Roboflow...")
    
    # Проверяем наличие конфигурационного файла
    if not os.path.exists('roboflow_data.yaml'):
        print("Файл roboflow_data.yaml не найден!")
        print("Сначала запустите: python scripts/roboflow_export.py")
        exit(1)
    
    # Обучаем модель
    model = train_roboflow_model()
    
    # Валидируем результаты
    print("\nВалидация модели...")
    validate_model()
