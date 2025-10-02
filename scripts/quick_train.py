from ultralytics import YOLO
import torch

def quick_train():
    """
    Быстрое обучение модели
    """
    print("🚀 Начинаем обучение модели...")
    
    # Проверяем GPU
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Используем: {device}")
    
    # Загружаем предобученную модель
    model = YOLO('yolov8n.pt')  # nano версия для быстрого обучения
    
    # Обучаем
    results = model.train(
        data='data.yaml',
        epochs=50,
        imgsz=640,
        batch=16 if device == 'cuda' else 8,
        device=device,
        patience=10,
        save=True,
        project='runs/detect',
        name='tree_model'
    )
    
    print("✅ Обучение завершено!")
    print(f"Модель сохранена в: runs/detect/tree_model/weights/best.pt")
    
    return model

if __name__ == "__main__":
    quick_train()
