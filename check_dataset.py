import os
import cv2
import numpy as np

def check_dataset():
    """Детальная проверка датасета"""
    print("🔍 Детальная проверка датасета...")
    
    # Проверяем основные папки
    base_dirs = ['dataset/train', 'dataset/valid', 'dataset/test']
    
    for base_dir in base_dirs:
        if not os.path.exists(base_dir):
            print(f"❌ Папка {base_dir} не существует")
            continue
            
        images_dir = os.path.join(base_dir, 'images')
        labels_dir = os.path.join(base_dir, 'labels')
        
        if not os.path.exists(images_dir):
            print(f"❌ Папка {images_dir} не существует")
            continue
            
        if not os.path.exists(labels_dir):
            print(f"❌ Папка {labels_dir} не существует")
            continue
        
        # Считаем файлы
        image_files = [f for f in os.listdir(images_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        label_files = [f for f in os.listdir(labels_dir) if f.lower().endswith('.txt')]
        
        print(f"\n📁 {base_dir}:")
        print(f"   Изображений: {len(image_files)}")
        print(f"   Аннотаций: {len(label_files)}")
        
        # Проверяем соответствие
        missing_labels = []
        for img_file in image_files[:5]:  # Проверяем первые 5
            label_name = os.path.splitext(img_file)[0] + '.txt'
            label_path = os.path.join(labels_dir, label_name)
            
            if not os.path.exists(label_path):
                missing_labels.append(img_file)
            else:
                # Проверяем содержимое аннотации
                try:
                    with open(label_path, 'r') as f:
                        lines = f.readlines()
                        if lines:
                            print(f"   ✅ {img_file}: {len(lines)} объектов")
                        else:
                            print(f"   ⚠️ {img_file}: пустая аннотация")
                except Exception as e:
                    print(f"   ❌ {img_file}: ошибка чтения аннотации - {e}")
        
        if missing_labels:
            print(f"   ❌ Нет аннотаций для: {missing_labels}")

def visualize_sample():
    """Показываем пример изображения с аннотациями"""
    print("\n🖼️ Визуализация примера...")
    
    images_dir = 'dataset/train/images'
    labels_dir = 'dataset/train/labels'
    
    if not os.path.exists(images_dir):
        print("❌ Папка с изображениями не найдена")
        return
    
    image_files = [f for f in os.listdir(images_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    if not image_files:
        print("❌ Нет изображений для визуализации")
        return
    
    # Берем первое изображение
    img_file = image_files[0]
    img_path = os.path.join(images_dir, img_file)
    label_path = os.path.join(labels_dir, os.path.splitext(img_file)[0] + '.txt')
    
    # Загружаем изображение
    image = cv2.imread(img_path)
    if image is None:
        print(f"❌ Не удалось загрузить {img_file}")
        return
    
    h, w = image.shape[:2]
    print(f"Изображение: {img_file} ({w}x{h})")
    
    # Читаем аннотации
    if os.path.exists(label_path):
        with open(label_path, 'r') as f:
            lines = f.readlines()
        
        print(f"Найдено {len(lines)} объектов:")
        
        for i, line in enumerate(lines):
            parts = line.strip().split()
            if len(parts) == 5:
                class_id, x_center, y_center, width, height = map(float, parts)
                
                # Конвертируем в пиксели
                x1 = int((x_center - width/2) * w)
                y1 = int((y_center - height/2) * h)
                x2 = int((x_center + width/2) * w)
                y2 = int((y_center + height/2) * h)
                
                print(f"  Дерево {i+1}: ({x1},{y1}) -> ({x2},{y2})")
                
                # Рисуем прямоугольник
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(image, f'Tree {i+1}', (x1, y1-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Показываем результат
        display_image = cv2.resize(image, (800, 600))
        cv2.imshow('Dataset Sample', display_image)
        print("Нажмите любую клавишу для закрытия...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    else:
        print(f"❌ Аннотация не найдена: {label_path}")

def main():
    check_dataset()
    
    choice = input("\nПоказать пример изображения? (y/n): ")
    if choice.lower() == 'y':
        visualize_sample()

if __name__ == "__main__":
    main()
