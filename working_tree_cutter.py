import cv2
import numpy as np
from ultralytics import YOLO
import mss
import pyautogui
import time
import math
import os
import keyboard
import threading
import glob

class WorkingTreeCutter:
    def __init__(self):
        # Ищем модель в разных местах
        model_paths = [
            'runs/detect/train/weights/best.pt',
            'runs/detect/tree_model/weights/best.pt',
            'best.pt',
            'model.pt'
        ]
        
        model_path = None
        for path in model_paths:
            if os.path.exists(path):
                model_path = path
                break
        
        # Если не нашли, ищем любой .pt файл
        if not model_path:
            pt_files = glob.glob('**/*.pt', recursive=True)
            if pt_files:
                model_path = pt_files[0]
                print(f"🔍 Найдена модель: {model_path}")
        
        if not model_path:
            print("❌ Модель не найдена!")
            print("Ищите файл .pt в папках:")
            for path in model_paths:
                print(f"  - {path}")
            return
        
        print(f"🌲 Загружаем модель: {model_path}")
        try:
            self.model = YOLO(model_path)
            print("✅ Модель загружена успешно!")
        except Exception as e:
            print(f"❌ Ошибка загрузки модели: {e}")
            return
        
        # Инициализация всех атрибутов
        self.sct = mss.mss()
        self.monitor = {"top": 0, "left": 0, "width": 1920, "height": 1080}
        self.screen_center = (960, 540)
        
        # Настройки
        self.auto_cut = False
        self.show_overlay = True
        self.cut_distance = 120
        self.confidence = 0.5
        self.running = True  # ВАЖНО: инициализируем running
        
        # Настройки pyautogui
        pyautogui.FAILSAFE = False
        pyautogui.PAUSE = 0.01
        
        # Статистика
        self.trees_cut = 0
        self.start_time = time.time()
        
        print("🪓 Working Tree Cutter загружен!")
        self.print_controls()
        self.setup_hotkeys()
    
    def print_controls(self):
        print("\n=== УПРАВЛЕНИЕ ===")
        print("F1 - Включить/выключить авто-рубку")
        print("F2 - Показать/скрыть оверлей")
        print("F3 - Увеличить дистанцию рубки")
        print("F4 - Уменьшить дистанцию рубки")
        print("F5 - Увеличить порог уверенности")
        print("F6 - Уменьшить порог уверенности")
        print("ESC - Выход")
        print("==================\n")
    
    def setup_hotkeys(self):
        """Настройка горячих клавиш"""
        try:
            keyboard.add_hotkey('f1', self.toggle_auto_cut)
            keyboard.add_hotkey('f2', self.toggle_overlay)
            keyboard.add_hotkey('f3', self.increase_distance)
            keyboard.add_hotkey('f4', self.decrease_distance)
            keyboard.add_hotkey('f5', self.increase_confidence)
            keyboard.add_hotkey('f6', self.decrease_confidence)
            keyboard.add_hotkey('esc', self.stop)
            print("✅ Горячие клавиши настроены")
        except Exception as e:
            print(f"⚠️ Ошибка настройки горячих клавиш: {e}")
            print("Запустите от имени администратора для работы горячих клавиш")
    
    def toggle_auto_cut(self):
        self.auto_cut = not self.auto_cut
        status = "🟢 ВКЛ" if self.auto_cut else "🔴 ВЫКЛ"
        print(f"Авто-рубка: {status}")
    
    def toggle_overlay(self):
        self.show_overlay = not self.show_overlay
        status = "🟢 ВКЛ" if self.show_overlay else "🔴 ВЫКЛ"
        print(f"Оверлей: {status}")
    
    def increase_distance(self):
        self.cut_distance = min(200, self.cut_distance + 20)
        print(f"Дистанция рубки: {self.cut_distance}px")
    
    def decrease_distance(self):
        self.cut_distance = max(50, self.cut_distance - 20)
        print(f"Дистанция рубки: {self.cut_distance}px")
    
    def increase_confidence(self):
        self.confidence = min(0.9, self.confidence + 0.1)
        print(f"Порог уверенности: {self.confidence:.1f}")
    
    def decrease_confidence(self):
        self.confidence = max(0.1, self.confidence - 0.1)
        print(f"Порог уверенности: {self.confidence:.1f}")
    
    def stop(self):
        self.running = False
        print("🛑 Остановка...")
    
    def find_best_tree(self, results):
        """Находим лучшее дерево для рубки"""
        if results[0].boxes is None or len(results[0].boxes) == 0:
            return None
        
        boxes = results[0].boxes.xyxy.cpu().numpy()
        confidences = results[0].boxes.conf.cpu().numpy()
        
        best_tree = None
        best_score = -1
        
        for box, conf in zip(boxes, confidences):
            if conf < self.confidence:
                continue
            
            x1, y1, x2, y2 = box
            tree_center = ((x1 + x2) / 2, (y1 + y2) / 2)
            
            # Расстояние до центра экрана
            distance = math.sqrt(
                (tree_center[0] - self.screen_center[0])**2 + 
                (tree_center[1] - self.screen_center[1])**2
            )
            
            # Размер дерева
            tree_area = (x2 - x1) * (y2 - y1)
            
            # Комплексная оценка
            if distance < self.cut_distance:
                distance_score = 1 - (distance / self.cut_distance)
                confidence_score = conf
                size_score = min(1, tree_area / 5000)
                
                total_score = distance_score * 0.6 + confidence_score * 0.3 + size_score * 0.1
                
                if total_score > best_score:
                    best_score = total_score
                    best_tree = {
                        'center': tree_center,
                        'distance': distance,
                        'box': box,
                        'confidence': conf,
                        'score': total_score
                    }
        
        return best_tree
    
    def aim_at_tree(self, tree_center):
        """Плавное прицеливание на дерево"""
        dx = tree_center[0] - self.screen_center[0]
        dy = tree_center[1] - self.screen_center[1]
        
        # Чувствительность в зависимости от расстояния
        sensitivity = 0.5
        
        move_x = dx * sensitivity
        move_y = dy * sensitivity
        
        # Ограничиваем максимальное движение за раз
        max_move = 60
        move_x = max(-max_move, min(max_move, move_x))
        move_y = max(-max_move, min(max_move, move_y))
        
        # Выполняем движение
        try:
            pyautogui.moveRel(int(move_x), int(move_y), duration=0.05)
        except Exception as e:
            pass
    
    def cut_tree(self):
        """Рубим дерево"""
        try:
            # Зажимаем левую кнопку мыши
            pyautogui.mouseDown(button='left')
            time.sleep(0.2)  # Держим кнопку
            pyautogui.mouseUp(button='left')
            
            self.trees_cut += 1
            print(f"🪓 Срублено деревьев: {self.trees_cut}")
        except Exception as e:
            pass
    
    def draw_enhanced_overlay(self, frame, results, target):
        """Расширенный оверлей"""
        overlay = frame.copy()
        
        # Рисуем все деревья
        if results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            confidences = results[0].boxes.conf.cpu().numpy()
            
            for box, conf in zip(boxes, confidences):
                x1, y1, x2, y2 = box.astype(int)
                
                # Цвет в зависимости от выбора
                is_target = target and np.array_equal(box, target['box'])
                
                if is_target:
                    color = (0, 255, 0)  # Зеленый для цели
                    thickness = 3
                elif conf >= self.confidence:
                    color = (255, 255, 0)  # Желтый для подходящих
                    thickness = 2
                else:
                    color = (128, 128, 128)  # Серый для слабых
                    thickness = 1
                
                cv2.rectangle(overlay, (x1, y1), (x2, y2), color, thickness)
                
                # Показываем уверенность
                label = f"{conf:.2f}"
                if is_target:
                    label += " [TARGET]"
                
                cv2.putText(overlay, label, (x1, y1-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Прицел
        cv2.circle(overlay, self.screen_center, 15, (0, 0, 255), 2)
        cv2.line(overlay, (self.screen_center[0]-25, self.screen_center[1]), 
                (self.screen_center[0]+25, self.screen_center[1]), (0, 0, 255), 2)
        cv2.line(overlay, (self.screen_center[0], self.screen_center[1]-25), 
                (self.screen_center[0], self.screen_center[1]+25), (0, 0, 255), 2)
        
        # Зона рубки
        cv2.circle(overlay, self.screen_center, self.cut_distance, (255, 0, 0), 2)
        
        # Статус панель
        y_pos = 30
        
        # Основной статус
        status_color = (0, 255, 0) if self.auto_cut else (0, 0, 255)
        status_text = "🟢 AUTO-CUT: ON" if self.auto_cut else "🔴 AUTO-CUT: OFF"
        cv2.putText(overlay, status_text, (10, y_pos), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)
        
        # Настройки
        y_pos += 40
        settings_text = f"Distance: {self.cut_distance}px | Confidence: {self.confidence:.1f}"
        cv2.putText(overlay, settings_text, (10, y_pos), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Информация о цели
        if target:
            y_pos += 30
            target_text = f"Target: {target['distance']:.0f}px | Score: {target['score']:.2f}"
            cv2.putText(overlay, target_text, (10, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Статистика
        y_pos += 30
        session_time = time.time() - self.start_time
        stats_text = f"Trees cut: {self.trees_cut} | Time: {session_time:.0f}s"
        cv2.putText(overlay, stats_text, (10, y_pos), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        return overlay
    
    def run(self):
        """Основной цикл"""
        if not hasattr(self, 'model'):
            print("❌ Модель не загружена!")
            return
        
        print("🎮 Запуск Working Tree Cutter...")
        print("Переключитесь в игру и нажмите F1 для включения авто-рубки")
        
        while self.running:
            try:
                # Захватываем экран
                screenshot = self.sct.grab(self.monitor)
                frame = np.array(screenshot)
                frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
                
                # Детектируем деревья
                results = self.model(frame, conf=0.3, verbose=False)
                
                # Находим лучшее дерево
                target = self.find_best_tree(results)
                
                # Автоматическая рубка
                if self.auto_cut and target:
                    # Наводимся на дерево
                    if target['distance'] > 25:
                        self.aim_at_tree(target['center'])
                    
                    # Рубим, если дерево близко к центру
                    if target['distance'] < 35:
                        self.cut_tree()
                        time.sleep(0.5)  # Пауза после рубки
                
                # Показываем оверлей
                if self.show_overlay:
                    overlay_frame = self.draw_enhanced_overlay(frame, results, target)
                    
                    # Масштабируем для показа
                    display_frame = cv2.resize(overlay_frame, (1280, 720))
                    cv2.imshow('Working Tree Cutter - Sons of Forest', display_frame)
                
                # Проверяем клавиши OpenCV
                key = cv2.waitKey(1) & 0xFF
                if key == 27:  # ESC
                    break
                
                time.sleep(0.05)  # Небольшая пауза для стабильности
                
            except Exception as e:
                print(f"Ошибка: {e}")
                time.sleep(1)
        
        self.cleanup()
    
    def cleanup(self):
        """Очистка ресурсов"""
        self.running = False
        cv2.destroyAllWindows()
        
        # Финальная статистика
        session_time = time.time() - self.start_time
        print(f"\n=== СТАТИСТИКА ===")
        print(f"Время работы: {session_time:.0f} секунд")
        print(f"Деревьев срублено: {self.trees_cut}")
        if session_time > 0:
            print(f"Деревьев в минуту: {(self.trees_cut / session_time * 60):.1f}")
        print("==================")

def main():
    print("🌲 Working Tree Cutter для Sons of the Forest")
    print("Убедитесь что игра запущена в оконном режиме!")
    
    cutter = WorkingTreeCutter()
    
    try:
        cutter.run()
    except KeyboardInterrupt:
        print("\n🛑 Принудительная остановка...")
        if hasattr(cutter, 'cleanup'):
            cutter.cleanup()

if __name__ == "__main__":
    main()
