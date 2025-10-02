import os
import shutil
import random
from pathlib import Path

def prepare_dataset(images_dir, labels_dir, output_dir, train_ratio=0.7, val_ratio=0.2):
    """
    Подготовка датасета в формате YOLO
    """
    
    # Создаем структуру папок
    output_path = Path(output_dir)
    for split in ['train', 'val', 'test']:
        (output_path / 'images' / split).mkdir(parents=True, exist_ok=True)
        (output_path / 'labels' / split).mkdir(parents=True, exist_ok=True)
    
    # Получаем список всех изображений
    image_files = list(Path(images_dir).glob('*.jpg')) + list(Path(images_dir).glob('*.png'))
    
    # Перемешиваем
    random.shuffle(image_files)
    
    # Разделяем на train/val/test
    total = len(image_files)
    train_end = int(total * train_ratio)
    val_end = int(total * (train_ratio + val_ratio))
    
    splits = {
        'train': image_files[:train_end],
        'val': image_files[train_end:val_end],
        'test': image_files[val_end:]
    }
    
    # Копируем файлы
    for split, files in splits.items():
        for img_file in files:
            # Копируем изображение
            shutil.copy2(img_file, output_path / 'images' / split / img_file.name)
            
            # Копируем соответствующий label файл
            label_file = Path(labels_dir) / f"{img_file.stem}.txt"
            if label_file.exists():
                shutil.copy2(label_file, output_path / 'labels' / split / label_file.name)
    
    print(f"Датасет подготовлен:")
    print(f"Train: {len(splits['train'])} изображений")
    print(f"Val: {len(splits['val'])} изображений") 
    print(f"Test: {len(splits['test'])} изображений")

if __name__ == "__main__":
    # Укажите пути к вашим данным
    prepare_dataset(
        images_dir="raw_images",
        labels_dir="raw_labels", 
        output_dir="dataset"
    )
