from ultralytics import YOLO
import torch
import os
import yaml

def check_dataset_structure():
    """Проверяем структуру датасета"""
    print("🔍 Проверяем структуру датасета...")
    
    required_dirs = [
        'dataset/train/images',
        'dataset/train/labels', 
        'dataset/valid/images',
        'dataset/valid/labels'
    ]
    
    for dir_path in required_dirs:
        if not os.path.exists(dir_path):
            print(f"❌ Папка не найдена: {dir_path}")
            return False
        else:
            files = os.listdir(dir_path)
            print(f"✅ {dir_path}: {len(files)} файлов")
    
    return True

def create_correct_yaml():
    """Создаем правильный YAML файл"""
    data_config = {
        'path': './dataset',
        'train': 'train/images',
        'val': 'valid/images', 
        'test': 'test/images',
        'nc': 1,
        'names': ['tree']
    }
    
    with open('data.yaml', 'w', encoding='utf-8') as f:
        yaml.dump(data_config, f, default_flow_style=False, allow_unicode=True)
    
    print("✅ Создан правильный data.yaml")

def train_model():
    print("🚀 Запуск обучения модели для Sons of the Forest...")
    
    # Проверяем структуру
    if not check_dataset_structure():
        print("❌ Проблемы со структурой датасета!")
        return
    
    # Создаем правильный YAML
    create_correct_yaml()
    
    # Проверяем GPU
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Устройство: {device}")
    
    # Считаем изображения
    try:
        train_images = len([f for f in os.listdir('dataset/train/images') if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        val_images = len([f for f in os.listdir('dataset/valid/images') if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        print(f"Тренировочных изображений: {train_images}")
        print(f"Валидационных изображений: {val_images}")
        
        if train_images == 0:
            print("❌ Нет тренировочных изображений!")
            return
            
    except Exception as e:
        print(f"❌ Ошибка при подсчете файлов: {e}")
        return
    
    # Загружаем модель
    try:
        model = YOLO('yolov8n.pt')
        print("✅ Модель YOLOv8n загружена")
    except Exception as e:
        print(f"❌ Ошибка загрузки модели: {e}")
        return
    
    # Обучаем с правильными параметрами
    try:
        results = model.train(
            data='data.yaml',
            epochs=50,  # Меньше эпох для начала
            imgsz=640,
            batch=4 if device == 'cpu' else 8,  # Меньший batch для CPU
            device=device,
            patience=10,
            save=True,
            cache=False,  # Отключаем кэш для экономии памяти
            workers=2,    # Меньше воркеров для CPU
            verbose=True,
            project='runs/detect',
            name='tree_model'
        )
        
        print("✅ Обучение завершено!")
        print("Модель сохранена в: runs/detect/tree_model/weights/best.pt")
        
        # Показываем результаты
        if hasattr(results, 'results_dict'):
            print(f"mAP50: {results.results_dict.get('metrics/mAP50(B)', 'N/A')}")
        
    except Exception as e:
        print(f"❌ Ошибка обучения: {e}")
        return

if __name__ == "__main__":
    train_model()
