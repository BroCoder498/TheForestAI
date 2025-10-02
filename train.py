from ultralytics import YOLO
import torch
import os

def train_model():
    print("🚀 Запуск обучения модели для Sons of the Forest...")
    
    # Проверяем GPU
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Устройство: {device}")
    
    # Проверяем датасет
    if not os.path.exists('dataset/train/images'):
        print("❌ Датасет не найден! Проверьте папку dataset/")
        return
    
    # Считаем изображения
    train_images = len(os.listdir('dataset/train/images'))
    val_images = len(os.listdir('dataset/valid/images'))
    print(f"Тренировочных изображений: {train_images}")
    print(f"Валидационных изображений: {val_images}")
    
    # Загружаем модель
    model = YOLO('yolov8n.pt')
    
    # Обучаем
    results = model.train(
        data='data.yaml',
        epochs=100,
        imgsz=640,
        batch=16 if device == 'cuda' else 8,
        device=device,
        patience=15,
        save=True,
        cache=True,
        workers=4
    )
    
    print("✅ Обучение завершено!")
    print("Модель сохранена в: runs/detect/train/weights/best.pt")

if __name__ == "__main__":
    train_model()
