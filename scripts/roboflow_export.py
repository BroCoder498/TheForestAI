import roboflow
import os
import shutil
from pathlib import Path

def download_roboflow_dataset():
    """
    Скачивание датасета из Roboflow
    """
    # Инициализируем Roboflow (нужен API ключ)
    rf = roboflow.Roboflow(api_key="YOUR_API_KEY")  # Замените на ваш API ключ
    
    # Получаем проект (замените на ваши данные)
    project = rf.workspace("YOUR_WORKSPACE").project("sons-forest-trees")
    dataset = project.version(1).download("yolov8")
    
    print(f"Датасет скачан в: {dataset.location}")
    return dataset.location

def prepare_roboflow_data(dataset_path):
    """
    Подготовка данных из Roboflow для обучения
    """
    dataset_dir = Path(dataset_path)
    
    # Проверяем структуру
    train_images = dataset_dir / "train" / "images"
    train_labels = dataset_dir / "train" / "labels"
    val_images = dataset_dir / "valid" / "images"
    val_labels = dataset_dir / "valid" / "labels"
    test_images = dataset_dir / "test" / "images"
    test_labels = dataset_dir / "test" / "labels"
    
    print(f"Тренировочных изображений: {len(list(train_images.glob('*')))}")
    print(f"Валидационных изображений: {len(list(val_images.glob('*')))}")
    print(f"Тестовых изображений: {len(list(test_images.glob('*')))}")
    
    return dataset_path

def create_data_yaml(dataset_path):
    """
    Создание конфигурационного файла для YOLO
    """
    yaml_content = f"""
# Sons of the Forest Tree Detection Dataset
path: {dataset_path}
train: train/images
val: valid/images
test: test/images

# Classes
nc: 1
names: ['tree']
"""
    
    with open("roboflow_data.yaml", "w") as f:
        f.write(yaml_content)
    
    print("Создан файл roboflow_data.yaml")

if __name__ == "__main__":
    print("Скачивание датасета из Roboflow...")
    
    # Если у вас есть API ключ, раскомментируйте:
    # dataset_path = download_roboflow_dataset()
    
    # Или укажите путь к уже скачанному датасету:
    dataset_path = input("Введите путь к скачанному датасету Roboflow: ")
    
    prepare_roboflow_data(dataset_path)
    create_data_yaml(dataset_path)
    
    print("Данные готовы для обучения!")
