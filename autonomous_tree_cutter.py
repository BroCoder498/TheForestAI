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
import random

class AutonomousTreeCutter:
    def __init__(self):
        # Ищем модель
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
        
        if not model_path:
            pt_files = glob.glob('**/*.pt', recursive=True)
            if pt_files:
                model_path = pt_files[0]
        
        if not model_path:
            print("❌ Модель не найдена!")
            return
        
        print(f"🌲 Загружаем модель: {model_path}")
        try:
            self.model = YOLO(model_path)
            print("✅ Модель загружена успешно!")
        except Exception as e:
            print(f"❌ Ошибка загрузки модели: {e}")
            return
        
        # Инициализация
        self.sct = mss.mss()
        self.monitor = {"top": 0, "left": 0, "width": 1920, "height": 1080}
        self.screen_center = (960, 540)
        
        # Настройки
        self.auto_cut = False
        self.auto_search = False  # Автопоиск деревьев
        self.show_overlay = True
        self.cut_distance = 150
        self.confidence = 0.3  # Понижаем порог для лучшего обнаружения
        self.running = True
        
        # Настройки движения
        self.movement_speed = 0.5  # Длительность нажатия клавиш
        self.rotation_speed = 200  # Скорость поворота мыши
        self.search_radius = 360   # Радиус поиска в градусах
        
        # Состояние поиска
        self.current_rotation = 0
        self.search_direction = 1  # 1 или -1
        self.last_tree_seen = time.time()
        self.search_timeout = 3.0  # Секунд без деревьев перед поиском
        
        # Настройки pyautogui
        pyautogui.FAILSAFE = False
        pyautogui.PAUSE = 0.01
        
        # Статистика и логи
        self.trees_cut = 0
        self.trees_detected_total = 0
        self.start_time = time.time()
        self.last_log_time = time.time()
        self.detection_history = []
        
        print("🪓 Autonomous Tree Cutter загружен!")
        self.print_controls()
        self.setup_hotkeys()
    
    def print_controls(self):
        print("\n=== УПРАВЛЕНИЕ ===")
        print("F1 - Включить/выключить авто-рубку")
        print("F2 - Включить/выключить автопоиск")
        print("F3 - Показать/скрыть оверлей")
        print("F4 - Увеличить дистанцию рубки")
        print("F5 - Уменьшить дистанцию рубки")
        print("F6 - Увеличить порог уверенности")
        print("F7 - Уменьшить порог уверенности")
        print("F8 - Тестовое движение")
        print("ESC - Выход")
        print("==================\n")
    
    def setup_hotkeys(self):
        try:
            keyboard.add_hotkey('f1', self.toggle_auto_cut)
            keyboard.add_hotkey('f2', self.toggle_auto_search)
            keyboard.add_hotkey('f3', self.toggle_overlay)
            keyboard.add_hotkey('f4', self.increase_distance)
            keyboard.add_hotkey('f5', self.decrease_distance)
            keyboard.add_hotkey('f6', self.increase_confidence)
            keyboard.add_hotkey('f7', self.decrease_confidence)
            keyboard.add_hotkey('f8', self.test_movement)
            keyboard.add_hotkey('esc', self.stop)
            print("✅ Горячие клавиши настроены")
        except Exception as e:
            print(f"⚠️ Ошибка настройки горячих клавиш: {e}")
    
    def toggle_auto_cut(self):
        self.auto_cut = not self.auto_cut
        status = "🟢 ВКЛ" if self.auto_cut else "🔴 ВЫКЛ"
        print(f"[{self.get_timestamp()}] Авто-рубка: {status}")
    
    def toggle_auto_search(self):
        self.auto_search = not self.auto_search
        status = "🟢 ВКЛ" if self.auto_search else "🔴 ВЫКЛ"
        print(f"[{self.get_timestamp()}] Автопоиск: {status}")
    
    def toggle_overlay(self):
        self.show_overlay = not self.show_overlay
        status = "🟢 ВКЛ" if self.show_overlay else "🔴 ВЫКЛ"
        print(f"[{self.get_timestamp()}] Оверлей: {status}")
    
    def increase_distance(self):
        self.cut_distance = min(300, self.cut_distance + 25)
        print(f"[{self.get_timestamp()}] Дистанция рубки: {self.cut_distance}px")
    
    def decrease_distance(self):
        self.cut_distance = max(50, self.cut_distance - 25)
        print(f"[{self.get_timestamp()}] Дистанция рубки: {self.cut_distance}px")
    
    def increase_confidence(self):
        self.confidence = min(0.9, self.confidence + 0.1)
        print(f"[{self.get_timestamp()}] Порог уверенности: {self.confidence:.1f}")
    
    def decrease_confidence(self):
        self.confidence = max(0.1, self.confidence - 0.1)
        print(f"[{self.get_timestamp()}] Порог уверенности: {self.confidence:.1f}")
    
    def test_movement(self):
        print(f"[{self.get_timestamp()}] 🧪 Тестируем движение...")
        self.move_forward(1.0)
        time.sleep(0.5)
        self.rotate_camera(90)
        print(f"[{self.get_timestamp()}] ✅ Тест движения завершен")
    
    def stop(self):
        self.running = False
        print(f"[{self.get_timestamp()}] 🛑 Остановка...")
    
    def get_timestamp(self):
        return time.strftime("%H:%M:%S")
    
    # === ДВИЖЕНИЕ И УПРАВЛЕНИЕ ===
    
    def move_forward(self, duration=None):
        """Движение вперед"""
        if duration is None:
            duration = self.movement_speed
        try:
            pyautogui.keyDown('w')
            time.sleep(duration)
            pyautogui.keyUp('w')
            print(f"[{self.get_timestamp()}] 🚶 Движение вперед ({duration:.1f}с)")
        except Exception as e:
            print(f"[{self.get_timestamp()}] ❌ Ошибка движения: {e}")
    
    def move_backward(self, duration=None):
        """Движение назад"""
        if duration is None:
            duration = self.movement_speed
        try:
            pyautogui.keyDown('s')
            time.sleep(duration)
            pyautogui.keyUp('s')
            print(f"[{self.get_timestamp()}] 🚶 Движение назад ({duration:.1f}с)")
        except Exception as e:
            print(f"[{self.get_timestamp()}] ❌ Ошибка движения: {e}")
    
    def strafe_left(self, duration=None):
        """Движение влево"""
        if duration is None:
            duration = self.movement_speed
        try:
            pyautogui.keyDown('a')
            time.sleep(duration)
            pyautogui.keyUp('a')
            print(f"[{self.get_timestamp()}] 🚶 Движение влево ({duration:.1f}с)")
        except Exception as e:
            print(f"[{self.get_timestamp()}] ❌ Ошибка движения: {e}")
    
    def strafe_right(self, duration=None):
        """Движение вправо"""
        if duration is None:
            duration = self.movement_speed
        try:
            pyautogui.keyDown('d')
            time.sleep(duration)
            pyautogui.keyUp('d')
            print(f"[{self.get_timestamp()}] 🚶 Движение вправо ({duration:.1f}с)")
        except Exception as e:
            print(f"[{self.get_timestamp()}] ❌ Ошибка движения: {e}")
    
    def rotate_camera(self, degrees):
        """Поворот камеры на указанное количество градусов"""
        try:
            # Примерно 3 пикселя = 1 градус (настраивается)
            pixels = int(degrees * 3)
            pyautogui.moveRel(pixels, 0, duration=0.2)
            print(f"[{self.get_timestamp()}] 🔄 Поворот камеры на {degrees}°")
        except Exception as e:
            print(f"[{self.get_timestamp()}] ❌ Ошибка поворота: {e}")
    
    def random_movement(self):
        """Случайное движение для поиска деревьев"""
        movements = [
            lambda: self.move_forward(random.uniform(0.5, 1.5)),
            lambda: self.strafe_left(random.uniform(0.3, 0.8)),
            lambda: self.strafe_right(random.uniform(0.3, 0.8)),
            lambda: self.rotate_camera(random.randint(-45, 45))
        ]
        
        movement = random.choice(movements)
        movement()
    
    # === ДЕТЕКЦИЯ И АНАЛИЗ ===
    
    def detect_trees_with_logging(self, frame):
        """Детекция деревьев с подробными логами"""
        try:
            results = self.model(frame, conf=0.2, verbose=False)  # Низкий порог для детекции
            
            # Логируем каждые 2 секунды
            current_time = time.time()
            if current_time - self.last_log_time > 2.0:
                if results[0].boxes is not None and len(results[0].boxes) > 0:
                    boxes = results[0].boxes.xyxy.cpu().numpy()
                    confidences = results[0].boxes.conf.cpu().numpy()
                    
                    # Анализируем детекции
                    high_conf = sum(1 for conf in confidences if conf >= self.confidence)
                    low_conf = len(confidences) - high_conf
                    
                    print(f"[{self.get_timestamp()}] 🌲 Обнаружено деревьев: {len(confidences)} "
                          f"(подходящих: {high_conf}, слабых: {low_conf})")
                    
                    # Показываем детали лучших детекций
                    for i, (box, conf) in enumerate(zip(boxes[:3], confidences[:3])):
                        x1, y1, x2, y2 = box
                        center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
                        distance = math.sqrt((center_x - self.screen_center[0])**2 + 
                                           (center_y - self.screen_center[1])**2)
                        
                        status = "✅ ПОДХОДИТ" if conf >= self.confidence else "⚠️ СЛАБОЕ"
                        print(f"  Дерево {i+1}: уверенность={conf:.2f}, расстояние={distance:.0f}px {status}")
                    
                    self.last_tree_seen = current_time
                    self.trees_detected_total += len(confidences)
                else:
                    print(f"[{self.get_timestamp()}] 👁️ Деревья не обнаружены")
                
                self.last_log_time = current_time
            
            return results[0]
            
        except Exception as e:
            print(f"[{self.get_timestamp()}] ❌ Ошибка детекции: {e}")
            return None
    
    def find_best_tree(self, results):
        """Находим лучшее дерево с логированием"""
        if results is None or results.boxes is None or len(results.boxes) == 0:
            return None
        
        boxes = results.boxes.xyxy.cpu().numpy()
        confidences = results.boxes.conf.cpu().numpy()
        
        best_tree = None
        best_score = -1
        candidates = []
        
        for i, (box, conf) in enumerate(zip(boxes, confidences)):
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
                
                candidates.append({
                    'id': i,
                    'center': tree_center,
                    'distance': distance,
                    'box': box,
                    'confidence': conf,
                    'score': total_score,
                    'area': tree_area
                })
                
                if total_score > best_score:
                    best_score = total_score
                    best_tree = candidates[-1]
        
        # Логируем кандидатов
        if candidates:
            print(f"[{self.get_timestamp()}] 🎯 Найдено {len(candidates)} подходящих деревьев:")
            for candidate in candidates[:3]:  # Показываем топ-3
                status = "🎯 ЦЕЛЬ" if candidate == best_tree else "📍"
                print(f"  {status} Дерево {candidate['id']}: "
                      f"score={candidate['score']:.2f}, "
                      f"conf={candidate['confidence']:.2f}, "
                      f"dist={candidate['distance']:.0f}px")
        
        return best_tree
    
    def search_for_trees(self):
        """Активный поиск деревьев"""
        current_time = time.time()
        
        # Если давно не видели деревья, начинаем поиск
        if current_time - self.last_tree_seen > self.search_timeout:
            print(f"[{self.get_timestamp()}] 🔍 Начинаем поиск деревьев...")
            
            # Поворачиваемся и ищем
            self.rotate_camera(45 * self.search_direction)
            self.current_rotation += 45 * self.search_direction
            
            # Меняем направление если повернулись слишком далеко
            if abs(self.current_rotation) > 180:
                self.search_direction *= -1
                self.current_rotation = 0
                
                # Если полный оборот не помог, двигаемся
                print(f"[{self.get_timestamp()}] 🚶 Меняем позицию для поиска...")
                self.random_movement()
            
            time.sleep(0.5)  # Пауза после поворота
    
    def aim_at_tree(self, tree_center):
        """Плавное прицеливание с логированием"""
        dx = tree_center[0] - self.screen_center[0]
        dy = tree_center[1] - self.screen_center[1]
        
        distance = math.sqrt(dx**2 + dy**2)
        
        if distance > 15:  # Только если нужно корректировать прицел
            sensitivity = 0.6
            move_x = dx * sensitivity
            move_y = dy * sensitivity
            
            # Ограничиваем движение
            max_move = 80
            move_x = max(-max_move, min(max_move, move_x))
            move_y = max(-max_move, min(max_move, move_y))
            
            try:
                pyautogui.moveRel(int(move_x), int(move_y), duration=0.1)
                print(f"[{self.get_timestamp()}] 🎯 Корректировка прицела: "
                      f"dx={move_x:.0f}, dy={move_y:.0f}")
            except Exception as e:
                print(f"[{self.get_timestamp()}] ❌ Ошибка прицеливания: {e}")
    
    def cut_tree(self, tree_info):
        """Рубим дерево с подробными логами"""
        try:
            print(f"[{self.get_timestamp()}] 🪓 РУБИМ ДЕРЕВО! "
                  f"Уверенность: {tree_info['confidence']:.2f}, "
                  f"Расстояние: {tree_info['distance']:.0f}px")
            
            # Зажимаем левую кнопку мыши
            pyautogui.mouseDown(button='left')
            time.sleep(0.3)  # Держим кнопку дольше
            pyautogui.mouseUp(button='left')
            
            self.trees_cut += 1
            print(f"[{self.get_timestamp()}] ✅ Дерево срублено! Всего: {self.trees_cut}")
            
            # Небольшая пауза после рубки
            time.sleep(0.8)
            
        except Exception as e:
            print(f"[{self.get_timestamp()}] ❌ Ошибка рубки: {e}")
    
    def draw_enhanced_overlay(self, frame, results, target):
        """Расширенный оверлей с детальной информацией"""
        overlay = frame.copy()
        
        # Рисуем все деревья
        if results is not None and results.boxes is not None and len(results.boxes) > 0:
            boxes = results.boxes.xyxy.cpu().numpy()
            confidences = results.boxes.conf.cpu().numpy()
            
            for i, (box, conf) in enumerate(zip(boxes, confidences)):
                x1, y1, x2, y2 = box.astype(int)
                
                # Цвет в зависимости от статуса
                is_target = target and np.array_equal(box, target['box'])
                
                if is_target:
                    color = (0, 255, 0)  # Зеленый для цели
                    thickness = 4
                    label = f"TARGET {conf:.2f}"
                elif conf >= self.confidence:
                    color = (255, 255, 0)  # Желтый для подходящих
                    thickness = 2
                    label = f"OK {conf:.2f}"
                else:
                    color = (128, 128, 128)  # Серый для слабых
                    thickness = 1
                    label = f"WEAK {conf:.2f}"
                
                cv2.rectangle(overlay, (x1, y1), (x2, y2), color, thickness)
                cv2.putText(overlay, label, (x1, y1-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                
                # Номер дерева
                cv2.putText(overlay, f"#{i}", (x1+5, y1+20), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        
        # Прицел
        cv2.circle(overlay, self.screen_center, 20, (0, 0, 255), 3)
        cv2.line(overlay, (self.screen_center[0]-30, self.screen_center[1]), 
                (self.screen_center[0]+30, self.screen_center[1]), (0, 0, 255), 3)
        cv2.line(overlay, (self.screen_center[0], self.screen_center[1]-30), 
                (self.screen_center[0], self.screen_center[1]+30), (0, 0, 255), 3)
        
        # Зона рубки
        cv2.circle(overlay, self.screen_center, self.cut_distance, (255, 0, 0), 2)
        cv2.putText(overlay, f"Cut Zone: {self.cut_distance}px", 
                   (self.screen_center[0]-60, self.screen_center[1]+self.cut_distance+20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
        
        # Статус панель
        y_pos = 30
        
        # Основные статусы
        auto_cut_color = (0, 255, 0) if self.auto_cut else (0, 0, 255)
        auto_search_color = (0, 255, 0) if self.auto_search else (0, 0, 255)
        
        cv2.putText(overlay, f"AUTO-CUT: {'ON' if self.auto_cut else 'OFF'}", 
                   (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.8, auto_cut_color, 2)
        
        y_pos += 30
        cv2.putText(overlay, f"AUTO-SEARCH: {'ON' if self.auto_search else 'OFF'}", 
                   (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.8, auto_search_color, 2)
        
        # Настройки
        y_pos += 30
        cv2.putText(overlay, f"Confidence: {self.confidence:.1f} | Distance: {self.cut_distance}px", 
                   (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Информация о цели
        if target:
            y_pos += 30
            cv2.putText(overlay, f"TARGET: dist={target['distance']:.0f}px, conf={target['confidence']:.2f}", 
                       (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Статистика
        y_pos += 30
        session_time = time.time() - self.start_time
        time_since_tree = time.time() - self.last_tree_seen
        cv2.putText(overlay, f"Cut: {self.trees_cut} | Detected: {self.trees_detected_total} | Time: {session_time:.0f}s", 
                   (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        y_pos += 25
        cv2.putText(overlay, f"Last tree seen: {time_since_tree:.1f}s ago", 
                   (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 
                   (0, 255, 0) if time_since_tree < 5 else (255, 0, 0), 2)
        
        return overlay
    
    def run(self):
        """Основной цикл с автономным поведением"""
        if not hasattr(self, 'model'):
            print("❌ Модель не загружена!")
            return
        
        print(f"[{self.get_timestamp()}] 🎮 Запуск Autonomous Tree Cutter...")
        print(f"[{self.get_timestamp()}] 📋 Нажмите F1 для авто-рубки, F2 для автопоиска")
        
        while self.running:
            try:
                # Захватываем экран
                screenshot = self.sct.grab(self.monitor)
                frame = np.array(screenshot)
                frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
                
                # Детектируем деревья с логированием
                results = self.detect_trees_with_logging(frame)
                
                # Находим лучшее дерево
                target = self.find_best_tree(results)
                
                # Автоматическая рубка
                if self.auto_cut and target:
                    # Наводимся на дерево
                    if target['distance'] > 20:
                        self.aim_at_tree(target['center'])
                    
                    # Рубим, если дерево близко к центру
                    if target['distance'] < 40:
                        self.cut_tree(target)
                
                # Автопоиск деревьев
                elif self.auto_search and not target:
                    self.search_for_trees()
                
                # Показываем оверлей
                if self.show_overlay:
                    overlay_frame = self.draw_enhanced_overlay(frame, results, target)
                    display_frame = cv2.resize(overlay_frame, (1280, 720))
                    cv2.imshow('Autonomous Tree Cutter - Sons of Forest', display_frame)
                
                # Проверяем клавиши OpenCV
                key = cv2.waitKey(1) & 0xFF
                if key == 27:  # ESC
                    break
                
                time.sleep(0.1)  # Пауза для стабильности
                
            except Exception as e:
                print(f"[{self.get_timestamp()}] ❌ Ошибка в основном цикле: {e}")
                time.sleep(1)
        
        self.cleanup()
    
    def cleanup(self):
        """Очистка ресурсов"""
        self.running = False
        cv2.destroyAllWindows()
        
        # Финальная статистика
        session_time = time.time() - self.start_time
        print(f"\n[{self.get_timestamp()}] === ФИНАЛЬНАЯ СТАТИСТИКА ===")
        print(f"Время работы: {session_time:.0f} секунд")
        print(f"Деревьев срублено: {self.trees_cut}")
        print(f"Деревьев обнаружено: {self.trees_detected_total}")
        if session_time > 0:
            print(f"Эффективность: {(self.trees_cut / session_time * 60):.1f} деревьев/мин")
        print("=" * 40)

def main():
    print("🌲 Autonomous Tree Cutter для Sons of the Forest")
    print("🎮 Убедитесь что игра запущена в оконном режиме!")
    print("⚠️ Запускайте от имени администратора!")
    
    cutter = AutonomousTreeCutter()
    
    try:
        cutter.run()
    except KeyboardInterrupt:
        print("\n🛑 Принудительная остановка...")
        if hasattr(cutter, 'cleanup'):
            cutter.cleanup()

if __name__ == "__main__":
    main()
