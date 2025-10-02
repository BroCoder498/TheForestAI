import ultralytics
from ultralytics import YOLO
import torch
import os
import albumentations as A
import cv2
import numpy as np
from pathlib import Path

def setup_augmentation():
    """
    Настройка аугментации для увеличения датасета
    """
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(p=0.3),
        A.HueSaturationValue(p=0.3),
        A.GaussNoise(p=0.2),
        A.Blur(blur_limit=3, p=0.2),
        A.RandomGamma(p=0.2),
    ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))

def augment_dataset(images_dir, labels_dir, output_dir, multiplier=3):
    """
    Увеличение датасета через аугментацию
    """
    transform = setup_augmentation()
    
    images_path = Path(images_dir)
    labels_path = Path(labels_dir)
    output_images = Path(output_dir) / 'images'
    output_labels = Path(output_dir) / 'labels'
    
    output_images.mkdir(parents=True, exist_ok=True)
    output_labels.mkdir(parents=True, exist_ok=True)
    
    image_files = list(images_path.glob('*.jpg')) + list(images_path.glob('*.png'))
    
    for img_file in image_files:
        # Читаем изображение
        image = cv2.imread(str(img_file))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Читаем аннотации
        label_file = labels_path / f"{img_file.stem}.txt"
        bboxes = []
        class_labels = []
        
        if label_file.exists():
            with open(label_file, 'r') as f:
                for line in f.readlines():
                    parts = line.strip().split()
                    if len(parts) == 5:
                        class_id, x_center, y_center, width, height = map(float, parts)
                        bboxes.append([x_center, y_center, width, height])
                        class_labels.append(int(class_id))
        
        # Копируем оригинал
        cv2.imwrite(str(output_images / img_file.name), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        if label_file.exists():
            with open(output_labels / f"{img_file.stem}.txt", 'w') as f:
                for bbox, cls in zip(bboxes, class_labels):
                    f.write(f"{cls} {bbox[0]} {bbox[1]} {bbox[2]} {bbox[3]}\n")
        
        # Создаем аугментированные версии
        for i in range(multiplier):
            try:
                transformed = transform(image=image, bboxes=bboxes, class_labels=class_labels)
                
                aug_image = transformed['image']
                aug_bboxes = transformed['bboxes']
                aug_labels = transformed['class_labels']
                
                # Сохраняем аугментированное изображение
                aug_name = f"{img_file.stem}_aug_{i}{img_file.suffix}"
                cv2.imwrite(str(output_images / aug_name), cv2.cvtColor(aug_image, cv2.COLOR_RGB2BGR))
                
                # Сохраняем аугментированные аннотации
                with open(output_labels / f"{img_file.stem}_aug_{i}.txt", 'w') as f:
                    for bbox, cls in zip(aug_bboxes, aug_labels):
                        f.write(f"{cls} {bbox[0]} {bbox[1]} {bbox[2]} {bbox[3]}\n")
                        
            except Exception as e:
                print(f"Ошибка аугментации {img_file.name}: {e}")
                continue
    
    print(f"Датасет увеличен в {multiplier + 1} раз")

def train_tree_detection():
    """
    Обучение модели для детекции деревьев
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Используем устройство: {device}")
    
    # Загружаем предобученную модель (nano для быстрого обучения)
    model = YOLO('yolov8n.pt')
    
    # Обучаем с меньшим количеством эпох для начала
    results = model.train(
        data='tree_config.yaml',
        epochs=50,  # меньше эпох для быстрого тестирования
        imgsz=640,
        batch=8,    # меньший batch для экономии памяти
        device=device,
        patience=15,
        save=True,
        cache=True,
        workers=2,
        lr0=0.01,   # начальная скорость обучения
        warmup_epochs=3
    )
    
    return model

if __name__ == "__main__":
    print("Шаг 1: Увеличение датасета...")
    augment_dataset(
        images_dir="raw_images",
        labels_dir="raw_labels", 
        output_dir="augmented_data",
        multiplier=4  # увеличиваем в 5 раз
    )
    
    print("Шаг 2: Подготовка финального датасета...")
    from data_preparation import prepare_dataset
    prepare_dataset(
        images_dir="augmented_data/images",
        labels_dir="augmented_data/labels",
        output_dir="dataset"
    )
    
    print("Шаг 3: Обучение модели...")
    model = train_tree_detection()
    print("Обучение завершено!")
