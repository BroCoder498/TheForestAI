import ultralytics
from ultralytics import YOLO
import torch
import os

def train_sons_forest_model():
    """
    Обучение YOLO модели для Sons of the Forest
    """
    
    # Проверяем доступность GPU
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Используем устройство: {device}")
    
    # Загружаем предобученную модель YOLOv8
    model = YOLO('yolov8n.pt')  # nano версия для быстрой работы
    
    # Обучаем модель
    results = model.train(
        data='sons_forest_config.yaml',  # конфигурационный файл
        epochs=100,
        imgsz=640,
        batch=16,
        device=device,
        patience=10,
        save=True,
        cache=True,
        workers=4
    )
    
    return model

def validate_model(model_path):
    """
    Валидация обученной модели
    """
    model = YOLO(model_path)
    results = model.val()
    return results

if __name__ == "__main__":
    # Обучаем модель
    trained_model = train_sons_forest_model()
    
    # Валидируем результаты
    val_results = validate_model('runs/detect/train/weights/best.pt')
    print("Обучение завершено!")
