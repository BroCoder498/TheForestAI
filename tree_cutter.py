import cv2
import numpy as np
from ultralytics import YOLO
import mss
import pyautogui
import time
import math
import os

class TreeCutter:
    def __init__(self):
        # Проверяем модель
        model_path = 'runs/detect/train/weights/best.pt'
        if not os.path.exists(model_path):
            print("❌ Модель не найдена! Сначала обучите модель.")
            return
        
        self.model = YOLO(model_path)
        self.sct = mss.mss()
        self.monitor = {"top": 0, "left": 0, "width": 1920, "height": 1080}
        self.screen_center = (960, 540)
        
        # Настройки
        self.auto_cut = False
        self.show_overlay = True
        self.cut_distance = 100
        self.confidence = 0.6
        
        print("🪓 Tree Cutter загружен!")
        print("F1 - Включить/выключить авто-рубку")
        print("F2 - Показать/скрыть оверлей") 
        print("ESC - Выход")
    
    def find_closest_tree(self, results):
        if results[0].boxes is None:
            return None
        
        boxes = results[0].boxes.xyxy.cpu().numpy()
        confidences = results[0].boxes.conf.cpu().numpy()
        
        closest_tree = None
        min_distance = float('inf')
        
        for box, conf in zip(boxes, confidences):
            if conf < self.confidence:
                continue
                
            x1, y1, x2, y2 = box
            tree_center = ((x1 + x2) / 2, (y1 + y2) / 2)
            
            distance = math.sqrt(
                (tree_center[0] - self.screen_center[0])**2 + 
                (tree_center[1] - self.screen_center[1])**2
            )
            
            if distance < min_distance and distance < self.cut_distance:
                min_distance = distance
                closest_tree = {
                    'center': tree_center,
                    'distance': distance,
                    'box': box,
                    'confidence': conf
                }
        
        return closest_tree
    
    def aim_at_tree(self, tree_center):
        dx = tree_center[0] - self.screen_center[0]
        dy = tree_center[1] - self.screen_center[1]
        
        # Плавное движение
        move_x = dx * 0.3
        move_y = dy * 0.3
        
        # Ограничиваем движение
        move_x = max(-50, min(50, move_x))
        move_y = max(-50, min(50, move_y))
        
        pyautogui.moveRel(move_x, move_y, duration=0.1)
    
    def cut_tree(self):
        pyautogui.click(button='left')
        time.sleep(0.1)
    
    def draw_overlay(self, frame, results, target):
        overlay = frame.copy()
        
        # Рисуем все деревья
        if results[0].boxes is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            confidences = results[0].boxes.conf.cpu().numpy()
            
            for box, conf in zip(boxes, confidences):
                x1, y1, x2, y2 = box.astype(int)
                
                # Цвет в зависимости от выбора
                color = (0, 255, 0) if target and np.array_equal(box, target['box']) else (255, 255, 0)
                cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
                
                # Уверенность
                cv2.putText(overlay, f"{conf:.2f}", (x1, y1-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Прицел
        cv2.circle(overlay, self.screen_center, 10, (0, 0, 255), 2)
        cv2.line(overlay, (self.screen_center[0]-20, self.screen_center[1]), 
                (self.screen_center[0]+20, self.screen_center[1]), (0, 0, 255), 2)
        cv2.line(overlay, (self.screen_center[0], self.screen_center[1]-20), 
                (self.screen_center[0], self.screen_center[1]+20), (0, 0, 255), 2)
        
        # Зона рубки
        cv2.circle(overlay, self.screen_center, self.cut_distance, (255, 0, 0), 1)
        
        # Статус
        status_color = (0, 255, 0) if self.auto_cut else (0, 0, 255)
        status_text = "AUTO-CUT: ON" if self.auto_cut else "AUTO-CUT: OFF"
        cv2.putText(overlay, status_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)
        
        # Информация о цели
        if target:
            info = f"Target: {target['distance']:.0f}px, {target['confidence']:.2f}"
            cv2.putText(overlay, info, (10, 70), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return overlay
    
    def run(self):
        print("🎮 Запуск Tree Cutter...")
        
        while True:
            # Захватываем экран
            screenshot = self.sct.grab(self.monitor)
            frame = np.array(screenshot)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
            
            # Детектируем деревья
            results = self.model(frame, conf=self.confidence, verbose=False)
            
            # Находим ближайшее дерево
            target = self.find_closest_tree(results)
            
            # Автоматическая рубка
            if self.auto_cut and target:
                if target['distance'] > 30:
                    self.aim_at_tree(target['center'])
                
                if target['distance'] < 40:
                    self.cut_tree()
            
            # Показываем оверлей
            if self.show_overlay:
                overlay_frame = self.draw_overlay(frame, results, target)
                display_frame = cv2.resize(overlay_frame, (1280, 720))
                cv2.imshow('Tree Cutter', display_frame)
            
            # Обработка клавиш
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                break
            elif key == ord('1'):  # F1 эмуляция
                self.auto_cut = not self.auto_cut
                print(f"Авто-рубка: {'ВКЛ' if self.auto_cut else 'ВЫКЛ'}")
            elif key == ord('2'):  # F2 эмуляция
                self.show_overlay = not self.show_overlay
        
        cv2.destroyAllWindows()

if __name__ == "__main__":
    cutter = TreeCutter()
    cutter.run()
