import cv2
import os
import json
from pathlib import Path

class TreeLabelingTool:
    def __init__(self, images_dir, output_dir):
        self.images_dir = Path(images_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        self.image_files = list(self.images_dir.glob('*.jpg')) + list(self.images_dir.glob('*.png'))
        self.current_index = 0
        self.current_image = None
        self.current_boxes = []
        self.drawing = False
        self.start_point = None
        
        print(f"Найдено {len(self.image_files)} изображений")
        print("Управление:")
        print("- Левая кнопка мыши: рисовать прямоугольник вокруг дерева")
        print("- 'd': удалить последний прямоугольник")
        print("- 's': сохранить и перейти к следующему")
        print("- 'q': выход")
        print("- стрелки: навигация между изображениями")
    
    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.start_point = (x, y)
        
        elif event == cv2.EVENT_LBUTTONUP:
            if self.drawing and self.start_point:
                end_point = (x, y)
                
                # Добавляем прямоугольник
                x1, y1 = self.start_point
                x2, y2 = end_point
                
                # Убеждаемся что координаты правильные
                x1, x2 = min(x1, x2), max(x1, x2)
                y1, y2 = min(y1, y2), max(y1, y2)
                
                if x2 - x1 > 10 and y2 - y1 > 10:  # Минимальный размер
                    self.current_boxes.append((x1, y1, x2, y2))
                
                self.drawing = False
                self.start_point = None
    
    def draw_boxes(self, image):
        """Отрисовка всех прямоугольников"""
        display_image = image.copy()
        
        for i, (x1, y1, x2, y2) in enumerate(self.current_boxes):
            cv2.rectangle(display_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(display_image, f"Tree {i+1}", (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        return display_image
    
    def save_annotations(self):
        """Сохранение аннотаций в формате YOLO"""
        if not self.current_boxes:
            return
        
        image_file = self.image_files[self.current_index]
        annotation_file = self.output_dir / f"{image_file.stem}.txt"
        
        # Получаем размеры изображения
        h, w = self.current_image.shape[:2]
        
        with open(annotation_file, 'w') as f:
            for x1, y1, x2, y2 in self.current_boxes:
                # Конвертируем в формат YOLO (нормализованные координаты)
                x_center = (x1 + x2) / 2 / w
                y_center = (y1 + y2) / 2 / h
                width = (x2 - x1) / w
                height = (y2 - y1) / h
                
                # Класс 0 для деревьев
                f.write(f"0 {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
        
        print(f"Сохранено {len(self.current_boxes)} деревьев для {image_file.name}")
    
    def load_annotations(self):
        """Загрузка существующих аннотаций"""
        image_file = self.image_files[self.current_index]
        annotation_file = self.output_dir / f"{image_file.stem}.txt"
        
        self.current_boxes = []
        
        if annotation_file.exists():
            h, w = self.current_image.shape[:2]
            
            with open(annotation_file, 'r') as f:
                for line in f.readlines():
                    parts = line.strip().split()
                    if len(parts) == 5:
                        _, x_center, y_center, width, height = map(float, parts)
                        
                        # Конвертируем обратно в пиксели
                        x1 = int((x_center - width/2) * w)
                        y1 = int((y_center - height/2) * h)
                        x2 = int((x_center + width/2) * w)
                        y2 = int((y_center + height/2) * h)
                        
                        self.current_boxes.append((x1, y1, x2, y2))
    
    def load_image(self):
        """Загрузка текущего изображения"""
        if 0 <= self.current_index < len(self.image_files):
            image_path = self.image_files[self.current_index]
            self.current_image = cv2.imread(str(image_path))
            
            if self.current_image is not None:
                # Масштабируем для удобства разметки
                h, w = self.current_image.shape[:2]
                if w > 1200:
                    scale = 1200 / w
                    new_w = int(w * scale)
                    new_h = int(h * scale)
                    self.current_image = cv2.resize(self.current_image, (new_w, new_h))
                
                self.load_annotations()
                return True
        return False
    
    def run(self):
        """Запуск инструмента разметки"""
        cv2.namedWindow('Tree Labeling Tool', cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback('Tree Labeling Tool', self.mouse_callback)
        
        if not self.load_image():
            print("Не удалось загрузить изображения")
            return
        
        while True:
            if self.current_image is not None:
                display_image = self.draw_boxes(self.current_image)
                
                # Добавляем информацию
                info_text = f"Изображение {self.current_index + 1}/{len(self.image_files)} - {self.image_files[self.current_index].name}"
                cv2.putText(display_image, info_text, (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                trees_text = f"Деревьев: {len(self.current_boxes)}"
                cv2.putText(display_image, trees_text, (10, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                cv2.imshow('Tree Labeling Tool', display_image)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('s'):
                self.save_annotations()
                self.current_index = min(self.current_index + 1, len(self.image_files) - 1)
                self.load_image()
            elif key == ord('d'):
                if self.current_boxes:
                    self.current_boxes.pop()
            elif key == 81:  # Левая стрелка
                self.current_index = max(0, self.current_index - 1)
                self.load_image()
            elif key == 83:  # Правая стрелка
                self.current_index = min(self.current_index + 1, len(self.image_files) - 1)
                self.load_image()
        
        cv2.destroyAllWindows()

def main():
    print("Инструмент для разметки деревьев")
    
    images_dir = input("Путь к папке с изображениями (по умолчанию 'screenshots'): ").strip()
    if not images_dir:
        images_dir = "screenshots"
    
    output_dir = input("Путь для сохранения аннотаций (по умолчанию 'labels'): ").strip()
    if not output_dir:
        output_dir = "labels"
    
    tool = TreeLabelingTool(images_dir, output_dir)
    tool.run()

if __name__ == "__main__":
    main()
