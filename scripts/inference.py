import cv2
import numpy as np
from ultralytics import YOLO
import time
import mss
import threading
from collections import deque

class SonsForestAI:
    def __init__(self, model_path='best.pt'):
        """
        Инициализация ИИ для Sons of the Forest
        """
        self.model = YOLO(model_path)
        self.class_names = {
            0: 'enemy',
            1: 'animal', 
            2: 'resource',
            3: 'item',
            4: 'building',
            5: 'player'
        }
        
        # Настройки захвата экрана
        self.monitor = {"top": 0, "left": 0, "width": 1920, "height": 1080}
        self.sct = mss.mss()
        
        # Буфер для сглаживания результатов
        self.detection_buffer = deque(maxlen=5)
        
        # Флаги
        self.running = False
        self.show_overlay = True
        
    def capture_screen(self):
        """
        Захват экрана игры
        """
        screenshot = self.sct.grab(self.monitor)
        img = np.array(screenshot)
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        return img
    
    def detect_objects(self, frame):
        """
        Детекция объектов на кадре
        """
        results = self.model(frame, conf=0.5, iou=0.4)
        return results[0]
    
    def draw_detections(self, frame, detections):
        """
        Отрисовка детекций на кадре
        """
        overlay = frame.copy()
        
        if detections.boxes is not None:
            boxes = detections.boxes.xyxy.cpu().numpy()
            confidences = detections.boxes.conf.cpu().numpy()
            classes = detections.boxes.cls.cpu().numpy().astype(int)
            
            for box, conf, cls in zip(boxes, confidences, classes):
                x1, y1, x2, y2 = box.astype(int)
                
                # Цвета для разных классов
                colors = {
                    0: (0, 0, 255),    # enemy - красный
                    1: (0, 255, 0),    # animal - зеленый
                    2: (255, 0, 0),    # resource - синий
                    3: (255, 255, 0),  # item - желтый
                    4: (255, 0, 255),  # building - пурпурный
                    5: (0, 255, 255)   # player - голубой
                }
                
                color = colors.get(cls, (255, 255, 255))
                class_name = self.class_names.get(cls, 'unknown')
                
                # Рисуем прямоугольник
                cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
                
                # Добавляем текст
                label = f"{class_name}: {conf:.2f}"
                label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
                cv2.rectangle(overlay, (x1, y1 - label_size[1] - 10), 
                            (x1 + label_size[0], y1), color, -1)
                cv2.putText(overlay, label, (x1, y1 - 5), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        return overlay
    
    def get_threat_level(self, detections):
        """
        Оценка уровня угрозы
        """
        if detections.boxes is None:
            return "SAFE", (0, 255, 0)
        
        classes = detections.boxes.cls.cpu().numpy().astype(int)
        confidences = detections.boxes.conf.cpu().numpy()
        
        enemy_count = sum(1 for cls, conf in zip(classes, confidences) 
                         if cls == 0 and conf > 0.7)
        
        if enemy_count >= 3:
            return "HIGH DANGER", (0, 0, 255)
        elif enemy_count >= 1:
            return "CAUTION", (0, 165, 255)
        else:
            return "SAFE", (0, 255, 0)
    
    def run_detection(self):
        """
        Основной цикл детекции
        """
        self.running = True
        fps_counter = 0
        start_time = time.time()
        
        while self.running:
            try:
                # Захватываем экран
                frame = self.capture_screen()
                
                # Детектируем объекты
                detections = self.detect_objects(frame)
                
                # Добавляем в буфер для сглаживания
                self.detection_buffer.append(detections)
                
                if self.show_overlay:
                    # Отрисовываем детекции
                    overlay_frame = self.draw_detections(frame, detections)
                    
                    # Добавляем информацию об угрозе
                    threat_level, threat_color = self.get_threat_level(detections)
                    cv2.putText(overlay_frame, f"Threat: {threat_level}", 
                              (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, threat_color, 2)
                    
                    # Показываем FPS
                    fps_counter += 1
                    if time.time() - start_time >= 1.0:
                        fps = fps_counter / (time.time() - start_time)
                        fps_counter = 0
                        start_time = time.time()
                    else:
                        fps = 0
                    
                    cv2.putText(overlay_frame, f"FPS: {fps:.1f}", 
                              (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    
                    # Показываем результат
                    cv2.imshow('Sons of the Forest AI', overlay_frame)
                
                # Проверяем нажатие клавиш
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('o'):
                    self.show_overlay = not self.show_overlay
                    
            except Exception as e:
                print(f"Ошибка в цикле детекции: {e}")
                break
        
        self.running = False
        cv2.destroyAllWindows()
    
    def stop(self):
        """
        Остановка детекции
        """
        self.running = False

def main():
    """
    Запуск ИИ помощника
    """
    print("Запуск Sons of the Forest AI...")
    print("Управление:")
    print("- Q: выход")
    print("- O: включить/выключить оверлей")
    
    # Создаем экземпляр ИИ
    ai = SonsForestAI('best.pt')  # укажите путь к вашей модели
    
    try:
        # Запускаем детекцию
        ai.run_detection()
    except KeyboardInterrupt:
        print("\nОстановка...")
        ai.stop()

if __name__ == "__main__":
    main()
