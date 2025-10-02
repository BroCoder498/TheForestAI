import cv2
import numpy as np
from ultralytics import YOLO
import time
import mss
import pyautogui
import threading
from collections import deque
import math
import json
import keyboard
import os

class EnhancedTreeCuttingAI:
    def __init__(self, model_path='runs/detect/train/weights/best.pt'):
        """
        Улучшенный ИИ для рубки деревьев с настройками
        """
        self.model = YOLO(model_path)
        
        # Настройки захвата экрана (настраиваемые)
        self.monitor = {"top": 0, "left": 0, "width": 1920, "height": 1080}
        self.sct = mss.mss()
        
        # Центр экрана
        self.screen_center = (960, 540)
        
        # Настройки ИИ
        self.settings = {
            'confidence_threshold': 0.5,
            'cut_distance_threshold': 120,
            'aim_sensitivity': 0.4,
            'max_aim_distance': 80,
            'cut_duration': 0.15,
            'detection_smoothing': 3,
            'auto_cut_enabled': False,
            'show_overlay': True,
            'target_fps': 30
        }
        
        # Буферы для сглаживания
        self.detection_buffer = deque(maxlen=self.settings['detection_smoothing'])
        self.fps_buffer = deque(maxlen=10)
        
        # Статистика
        self.stats = {
            'trees_detected': 0,
            'trees_cut': 0,
            'session_start': time.time(),
            'avg_fps': 0
        }
        
        # Флаги
        self.running = False
        self.paused = False
        
        self.load_settings()
        self.setup_hotkeys()
        
        print("Enhanced Tree Cutting AI загружен!")
        self.print_controls()
    
    def load_settings(self):
        """Загрузка настроек из файла"""
        try:
            with open('ai_settings.json', 'r') as f:
                saved_settings = json.load(f)
                self.settings.update(saved_settings)
            print("Настройки загружены из ai_settings.json")
        except FileNotFoundError:
            self.save_settings()
            print("Созданы настройки по умолчанию")
    
    def save_settings(self):
        """Сохранение настроек в файл"""
        with open('ai_settings.json', 'w') as f:
            json.dump(self.settings, f, indent=2)
    
    def setup_hotkeys(self):
        """Настройка горячих клавиш"""
        keyboard.add_hotkey('f1', self.toggle_auto_cut)
        keyboard.add_hotkey('f2', self.toggle_overlay)
        keyboard.add_hotkey('f3', self.toggle_pause)
        keyboard.add_hotkey('f4', self.adjust_sensitivity, args=[0.1])
        keyboard.add_hotkey('f5', self.adjust_sensitivity, args=[-0.1])
        keyboard.add_hotkey('f6', self.adjust_confidence, args=[0.1])
        keyboard.add_hotkey('f7', self.adjust_confidence, args=[-0.1])
        keyboard.add_hotkey('esc', self.stop)
    
    def print_controls(self):
        """Вывод управления"""
        print("\n=== УПРАВЛЕНИЕ ===")
        print("F1 - Включить/выключить авто-рубку")
        print("F2 - Показать/скрыть оверлей")
        print("F3 - Пауза/продолжить")
        print("F4/F5 - Увеличить/уменьшить чувствительность прицеливания")
        print("F6/F7 - Увеличить/уменьшить порог уверенности")
        print("ESC - Выход")
        print("==================\n")
    
    def toggle_auto_cut(self):
        """Переключение авто-рубки"""
        self.settings['auto_cut_enabled'] = not self.settings['auto_cut_enabled']
        status = "ВКЛ" if self.settings['auto_cut_enabled'] else "ВЫКЛ"
        print(f"Авто-рубка: {status}")
    
    def toggle_overlay(self):
        """Переключение оверлея"""
        self.settings['show_overlay'] = not self.settings['show_overlay']
        status = "ВКЛ" if self.settings['show_overlay'] else "ВЫКЛ"
        print(f"Оверлей: {status}")
    
    def toggle_pause(self):
        """Пауза/продолжить"""
        self.paused = not self.paused
        status = "ПАУЗА" if self.paused else "РАБОТА"
        print(f"Статус: {status}")
    
    def adjust_sensitivity(self, delta):
        """Настройка чувствительности"""
        self.settings['aim_sensitivity'] = max(0.1, min(1.0, 
            self.settings['aim_sensitivity'] + delta))
        print(f"Чувствительность: {self.settings['aim_sensitivity']:.1f}")
    
    def adjust_confidence(self, delta):
        """Настройка порога уверенности"""
        self.settings['confidence_threshold'] = max(0.1, min(0.9, 
            self.settings['confidence_threshold'] + delta))
        print(f"Порог уверенности: {self.settings['confidence_threshold']:.1f}")
    
    def capture_screen(self):
        """Захват экрана с оптимизацией"""
        screenshot = self.sct.grab(self.monitor)
        img = np.array(screenshot)
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        return img
    
    def detect_trees(self, frame):
        """Детекция деревьев с настраиваемыми параметрами"""
        results = self.model(frame, 
                           conf=self.settings['confidence_threshold'], 
                           iou=0.4,
                           verbose=False)
        return results[0]
    
    def get_best_target(self, detections):
        """Выбор лучшей цели с учетом множества факторов"""
        if detections.boxes is None:
            return None
        
        boxes = detections.boxes.xyxy.cpu().numpy()
        confidences = detections.boxes.conf.cpu().numpy()
        
        best_target = None
        best_score = -1
        
        for box, conf in zip(boxes, confidences):
            x1, y1, x2, y2 = box
            
            # Центр дерева
            tree_center = ((x1 + x2) / 2, (y1 + y2) / 2)
            
            # Расстояние до центра экрана
            distance = math.sqrt(
                (tree_center[0] - self.screen_center[0])**2 + 
                (tree_center[1] - self.screen_center[1])**2
            )
            
            # Размер дерева
            tree_area = (x2 - x1) * (y2 - y1)
            
            # Комплексная оценка цели
            # Учитываем: близость к центру, уверенность, размер
            distance_score = max(0, 1 - distance / 300)  # Чем ближе к центру, тем лучше
            confidence_score = conf  # Уверенность детекции
            size_score = min(1, tree_area / 10000)  # Предпочитаем деревья среднего размера
            
            total_score = (distance_score * 0.5 + 
                          confidence_score * 0.3 + 
                          size_score * 0.2)
            
            if (total_score > best_score and 
                distance < self.settings['cut_distance_threshold']):
                best_score = total_score
                best_target = {
                    'box': box,
                    'center': tree_center,
                    'distance': distance,
                    'confidence': conf,
                    'score': total_score
                }
        
        return best_target
    
    def smooth_aim(self, target_center):
        """Плавное прицеливание"""
        dx = target_center[0] - self.screen_center[0]
        dy = target_center[1] - self.screen_center[1]
        
        # Применяем чувствительность
        move_x = dx * self.settings['aim_sensitivity']
        move_y = dy * self.settings['aim_sensitivity']
        
        # Ограничиваем максимальное движение
        max_move = self.settings['max_aim_distance']
        move_x = max(-max_move, min(max_move, move_x))
        move_y = max(-max_move, min(max_move, move_y))
        
        # Плавное движение
        pyautogui.moveRel(move_x, move_y, duration=0.05)
    
    def cut_tree(self):
        """Рубка дерева с настраиваемой длительностью"""
        pyautogui.mouseDown(button='left')
        time.sleep(self.settings['cut_duration'])
        pyautogui.mouseUp(button='left')
        
        self.stats['trees_cut'] += 1
    
    def draw_enhanced_overlay(self, frame, detections, target):
        """Расширенный оверлей с дополнительной информацией"""
        overlay = frame.copy()
        
        # Рисуем все деревья
        if detections.boxes is not None:
            boxes = detections.boxes.xyxy.cpu().numpy()
            confidences = detections.boxes.conf.cpu().numpy()
            
            for box, conf in zip(boxes, confidences):
                x1, y1, x2, y2 = box.astype(int)
                
                # Цвет в зависимости от выбора
                is_target = target and np.array_equal(box, target['box'])
                color = (0, 255, 0) if is_target else (255, 255, 0)
                thickness = 3 if is_target else 2
                
                cv2.rectangle(overlay, (x1, y1), (x2, y2), color, thickness)
                
                # Информация о дереве
                label = f"Tree: {conf:.2f}"
                if is_target:
                    label += f" [TARGET]"
                
                cv2.putText(overlay, label, (x1, y1 - 10), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Прицел
        cv2.circle(overlay, self.screen_center, 15, (0, 0, 255), 2)
        cv2.line(overlay, (self.screen_center[0] - 25, self.screen_center[1]), 
                (self.screen_center[0] + 25, self.screen_center[1]), (0, 0, 255), 2)
        cv2.line(overlay, (self.screen_center[0], self.screen_center[1] - 25), 
                (self.screen_center[0], self.screen_center[1] + 25), (0, 0, 255), 2)
        
        # Зона действия
        cv2.circle(overlay, self.screen_center, 
                  int(self.settings['cut_distance_threshold']), (255, 0, 0), 1)
        
        # Статус панель
        y_offset = 30
        status_color = (0, 255, 0) if self.settings['auto_cut_enabled'] else (0, 0, 255)
        
        # Основной статус
        status_text = "AUTO-CUT: ON" if self.settings['auto_cut_enabled'] else "AUTO-CUT: OFF"
        if self.paused:
            status_text += " [PAUSED]"
            status_color = (0, 165, 255)
        
        cv2.putText(overlay, status_text, (10, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)
        
        # Настройки
        y_offset += 40
        settings_text = f"Confidence: {self.settings['confidence_threshold']:.1f} | Sensitivity: {self.settings['aim_sensitivity']:.1f}"
        cv2.putText(overlay, settings_text, (10, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Информация о цели
        if target:
            y_offset += 30
            target_text = f"Target: {target['distance']:.0f}px, Score: {target['score']:.2f}"
            cv2.putText(overlay, target_text, (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Статистика
        y_offset += 30
        session_time = time.time() - self.stats['session_start']
        stats_text = f"Cut: {self.stats['trees_cut']} | Time: {session_time:.0f}s | FPS: {self.stats['avg_fps']:.1f}"
        cv2.putText(overlay, stats_text, (10, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        return overlay
    
    def run(self):
        """Основной цикл с улучшенной производительностью"""
        self.running = True
        frame_time = 1.0 / self.settings['target_fps']
        
        while self.running:
            loop_start = time.time()
            
            try:
                if not self.paused:
                    # Захватываем экран
                    frame = self.capture_screen()
                    
                    # Детектируем деревья
                    detections = self.detect_trees(frame)
                    
                    # Обновляем статистику
                    if detections.boxes is not None:
                        self.stats['trees_detected'] = len(detections.boxes)
                    
                    # Добавляем в буфер сглаживания
                    self.detection_buffer.append(detections)
                    
                    # Находим лучшую цель
                    target = self.get_best_target(detections)
                    
                    # Автоматическая рубка
                    if self.settings['auto_cut_enabled'] and target:
                        # Наводимся на цель
                        if target['distance'] > 30:  # Если цель не в центре
                            self.smooth_aim(target['center'])
                        
                        # Рубим, если цель близко к центру
                        if target['distance'] < 40:
                            self.cut_tree()
                    
                    # Показываем оверлей
                    if self.settings['show_overlay']:
                        overlay_frame = self.draw_enhanced_overlay(frame, detections, target)
                        
                        # Масштабируем для показа
                        display_frame = cv2.resize(overlay_frame, (1280, 720))
                        cv2.imshow('Enhanced Tree Cutting AI', display_frame)
                
                # Обработка клавиш OpenCV
                key = cv2.waitKey(1) & 0xFF
                if key == 27:  # ESC
                    break
                
                # Контроль FPS
                loop_time = time.time() - loop_start
                self.fps_buffer.append(1.0 / max(loop_time, 0.001))
                self.stats['avg_fps'] = sum(self.fps_buffer) / len(self.fps_buffer)
                
                sleep_time = max(0, frame_time - loop_time)
                if sleep_time > 0:
                    time.sleep(sleep_time)
                
            except Exception as e:
                print(f"Ошибка: {e}")
                break
        
        self.cleanup()
    
    def cleanup(self):
        """Очистка ресурсов"""
        self.running = False
        self.save_settings()
        cv2.destroyAllWindows()
        
        # Выводим финальную статистику
        session_time = time.time() - self.stats['session_start']
        print(f"\n=== СТАТИСТИКА СЕССИИ ===")
        print(f"Время работы: {session_time:.0f} секунд")
        print(f"Деревьев срублено: {self.stats['trees_cut']}")
        print(f"Средний FPS: {self.stats['avg_fps']:.1f}")
        print("========================")
    
    def stop(self):
        """Остановка ИИ"""
        self.running = False

def main():
    print("Запуск Enhanced Tree Cutting AI...")
    
    # Проверяем модель
    model_path = 'runs/detect/train/weights/best.pt'
    if not os.path.exists(model_path):
        print(f"Модель не найдена: {model_path}")
        print("Сначала обучите модель!")
        return
    
    ai = EnhancedTreeCuttingAI(model_path)
    
    try:
        ai.run()
    except KeyboardInterrupt:
        print("\nОстановка...")
        ai.stop()

if __name__ == "__main__":
    main()
