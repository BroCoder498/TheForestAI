import cv2
import numpy as np
from ultralytics import YOLO
import time
import mss
import pyautogui
import threading
from collections import deque
import math

class TreeCuttingAI:
    def __init__(self, model_path='runs/detect/train/weights/best.pt'):
        """
        ИИ для автоматической рубки деревьев
        """
        self.model = YOLO(model_path)
        
        # Настройки захвата экрана
        self.monitor = {"top": 0, "left": 0, "width": 1920, "height": 1080}
        self.sct = mss.mss()
        
        # Центр экрана (где находится прицел)
        self.screen_center = (960, 540)
        
        # Буфер детекций для стабильности
        self.detection_buffer = deque(maxlen=3)
        
        # Флаги
        self.running = False
        self.auto_cut = False
        self.show_overlay = True
        
        # Настройки для рубки
        self.cut_distance_threshold = 150  # максимальное расстояние до дерева
        self.confidence_threshold = 0.6
        
        print("TreeCuttingAI инициализирован!")
        print("Управление:")
        print("- F1: включить/выключить авто-рубку")
        print("- F2: включить/выключить оверлей")
        print("- ESC: выход")
    
    def capture_screen(self):
        """Захват экрана игры"""
        screenshot = self.sct.grab(self.monitor)
        img = np.array(screenshot)
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        return img
    
    def detect_trees(self, frame):
        """Детекция деревьев на кадре"""
        results = self.model(frame, conf=self.confidence_threshold, iou=0.4)
        return results[0]
    
    def get_closest_tree(self, detections):
        """Находим ближайшее к центру экрана дерево"""
        if detections.boxes is None:
            return None
        
        boxes = detections.boxes.xyxy.cpu().numpy()
        confidences = detections.boxes.conf.cpu().numpy()
        
        closest_tree = None
        min_distance = float('inf')
        
        for box, conf in zip(boxes, confidences):
            x1, y1, x2, y2 = box
            
            # Центр дерева
            tree_center = ((x1 + x2) / 2, (y1 + y2) / 2)
            
            # Расстояние до центра экрана
            distance = math.sqrt(
                (tree_center[0] - self.screen_center[0])**2 + 
                (tree_center[1] - self.screen_center[1])**2
            )
            
            if distance < min_distance and distance < self.cut_distance_threshold:
                min_distance = distance
                closest_tree = {
                    'box': box,
                    'center': tree_center,
                    'distance': distance,
                    'confidence': conf
                }
        
        return closest_tree
    
    def aim_at_tree(self, tree_center):
        """Наводим прицел на дерево"""
        current_x, current_y = pyautogui.position()
        
        # Вычисляем смещение
        dx = tree_center[0] - self.screen_center[0]
        dy = tree_center[1] - self.screen_center[1]
        
        # Плавное движение мыши
        sensitivity = 0.3  # чувствительность мыши
        move_x = dx * sensitivity
        move_y = dy * sensitivity
        
        # Ограничиваем движение
        move_x = max(-50, min(50, move_x))
        move_y = max(-50, min(50, move_y))
        
        pyautogui.moveRel(move_x, move_y, duration=0.1)
    
    def cut_tree(self):
        """Рубим дерево (зажимаем ЛКМ)"""
        pyautogui.mouseDown(button='left')
        time.sleep(0.1)
        pyautogui.mouseUp(button='left')
    
    def draw_overlay(self, frame, detections, closest_tree):
        """Отрисовка оверлея с информацией"""
        overlay = frame.copy()
        
        # Рисуем все деревья
        if detections.boxes is not None:
            boxes = detections.boxes.xyxy.cpu().numpy()
            confidences = detections.boxes.conf.cpu().numpy()
            
            for box, conf in zip(boxes, confidences):
                x1, y1, x2, y2 = box.astype(int)
                
                # Цвет в зависимости от того, выбрано ли дерево
                color = (0, 255, 0) if closest_tree and np.array_equal(box, closest_tree['box']) else (255, 255, 0)
                
                cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
                
                # Показываем уверенность
                label = f"Tree: {conf:.2f}"
                cv2.putText(overlay, label, (x1, y1 - 10), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Рисуем прицел
        cv2.circle(overlay, self.screen_center, 10, (0, 0, 255), 2)
        cv2.line(overlay, (self.screen_center[0] - 20, self.screen_center[1]), 
                (self.screen_center[0] + 20, self.screen_center[1]), (0, 0, 255), 2)
        cv2.line(overlay, (self.screen_center[0], self.screen_center[1] - 20), 
                (self.screen_center[0], self.screen_center[1] + 20), (0, 0, 255), 2)
        
        # Показываем статус
        status_color = (0, 255, 0) if self.auto_cut else (0, 0, 255)
        status_text = "AUTO-CUT: ON" if self.auto_cut else "AUTO-CUT: OFF"
        cv2.putText(overlay, status_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)
        
        # Показываем информацию о ближайшем дереве
        if closest_tree:
            info_text = f"Target: {closest_tree['distance']:.0f}px, {closest_tree['confidence']:.2f}"
            cv2.putText(overlay, info_text, (10, 70), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return overlay
    
    def run(self):
        """Основной цикл работы ИИ"""
        self.running = True
        
        while self.running:
            try:
                # Захватываем экран
                frame = self.capture_screen()
                
                # Детектируем деревья
                detections = self.detect_trees(frame)
                
                # Находим ближайшее дерево
                closest_tree = self.get_closest_tree(detections)
                
                # Если включена авто-рубка и есть подходящее дерево
                if self.auto_cut and closest_tree:
                    # Наводимся на дерево
                    self.aim_at_tree(closest_tree['center'])
                    
                    # Рубим, если дерево достаточно близко к центру
                    if closest_tree['distance'] < 50:
                        self.cut_tree()
                
                # Показываем оверлей
                if self.show_overlay:
                    overlay_frame = self.draw_overlay(frame, detections, closest_tree)
                    
                    # Уменьшаем размер для показа
                    display_frame = cv2.resize(overlay_frame, (960, 540))
                    cv2.imshow('Tree Cutting AI', display_frame)
                
                # Обработка клавиш
                key = cv2.waitKey(1) & 0xFF
                if key == 27:  # ESC
                    break
                elif key == ord('1'):  # F1 эмуляция
                    self.auto_cut = not self.auto_cut
                    print(f"Авто-рубка: {'ВКЛ' if self.auto_cut else 'ВЫКЛ'}")
                elif key == ord('2'):  # F2 эмуляция
                    self.show_overlay = not self.show_overlay
                    print(f"Оверлей: {'ВКЛ' if self.show_overlay else 'ВЫКЛ'}")
                
                time.sleep(0.05)  # Небольшая задержка
                
            except Exception as e:
                print(f"Ошибка: {e}")
                break
        
        self.running = False
        cv2.destroyAllWindows()
    
    def stop(self):
        """Остановка ИИ"""
        self.running = False

def main():
    print("Запуск Tree Cutting AI для Sons of the Forest...")
    
    # Проверяем наличие модели
    model_path = 'runs/detect/train/weights/best.pt'
    if not os.path.exists(model_path):
        print(f"Модель не найдена: {model_path}")
        print("Сначала обучите модель, запустив: python scripts/tree_detection_train.py")
        return
    
    ai = TreeCuttingAI(model_path)
    
    try:
        ai.run()
    except KeyboardInterrupt:
        print("\nОстановка...")
        ai.stop()

if __name__ == "__main__":
    main()
