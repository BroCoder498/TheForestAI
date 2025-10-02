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
from collections import defaultdict

class SmartTreeCutter:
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
        
        # Классы объектов
        self.class_names = {0: 'tree', 1: 'cut_tree'}
        
        # Настройки
        self.auto_cut = False
        self.auto_navigate = False
        self.show_overlay = True
        self.cut_distance = 150
        self.approach_distance = 300  # Дистанция для подхода к дереву
        self.confidence = 0.4
        self.running = True
        
        # Настройки движения
        self.movement_speed = 0.1  # Время удержания клавиш
        self.rotation_sensitivity = 2.0
        self.is_moving = False
        self.current_keys = set()
        
        # Система отслеживания деревьев
        self.tree_tracker = {}  # ID дерева -> информация
        self.current_target_id = None
        self.target_start_time = None
        self.stuck_timeout = 30.0  # 30 секунд на рубку
        self.blacklisted_trees = set()  # Деревья которые не получается срубить
        
        # Навигация
        self.last_position_check = time.time()
        self.position_history = []
        self.stuck_counter = 0
        
        # Настройки pyautogui
        pyautogui.FAILSAFE = False
        pyautogui.PAUSE = 0.01
        
        # Статистика
        self.trees_cut = 0
        self.trees_detected = 0
        self.cut_trees_detected = 0
        self.start_time = time.time()
        
        print("🧠 Smart Tree Cutter загружен!")
        self.print_controls()
        self.setup_hotkeys()
    
    def print_controls(self):
        print("\n=== УПРАВЛЕНИЕ ===")
        print("F1 - Включить/выключить авто-рубку")
        print("F2 - Включить/выключить авто-навигацию")
        print("F3 - Показать/скрыть оверлей")
        print("F4 - Увеличить дистанцию подхода")
        print("F5 - Уменьшить дистанцию подхода")
        print("F6 - Очистить черный список")
        print("F7 - Тестовое движение")
        print("ESC - Выход")
        print("==================\n")
    
    def setup_hotkeys(self):
        try:
            keyboard.add_hotkey('f1', self.toggle_auto_cut)
            keyboard.add_hotkey('f2', self.toggle_auto_navigate)
            keyboard.add_hotkey('f3', self.toggle_overlay)
            keyboard.add_hotkey('f4', self.increase_approach_distance)
            keyboard.add_hotkey('f5', self.decrease_approach_distance)
            keyboard.add_hotkey('f6', self.clear_blacklist)
            keyboard.add_hotkey('f7', self.test_movement)
            keyboard.add_hotkey('esc', self.stop)
            print("✅ Горячие клавиши настроены")
        except Exception as e:
            print(f"⚠️ Ошибка настройки горячих клавиш: {e}")
    
    def toggle_auto_cut(self):
        self.auto_cut = not self.auto_cut
        status = "🟢 ВКЛ" if self.auto_cut else "🔴 ВЫКЛ"
        print(f"[{self.get_timestamp()}] Авто-рубка: {status}")
    
    def toggle_auto_navigate(self):
        self.auto_navigate = not self.auto_navigate
        status = "🟢 ВКЛ" if self.auto_navigate else "🔴 ВЫКЛ"
        print(f"[{self.get_timestamp()}] Авто-навигация: {status}")
    
    def toggle_overlay(self):
        self.show_overlay = not self.show_overlay
        status = "🟢 ВКЛ" if self.show_overlay else "🔴 ВЫКЛ"
        print(f"[{self.get_timestamp()}] Оверлей: {status}")
    
    def increase_approach_distance(self):
        self.approach_distance = min(500, self.approach_distance + 50)
        print(f"[{self.get_timestamp()}] Дистанция подхода: {self.approach_distance}px")
    
    def decrease_approach_distance(self):
        self.approach_distance = max(200, self.approach_distance - 50)
        print(f"[{self.get_timestamp()}] Дистанция подхода: {self.approach_distance}px")
    
    def clear_blacklist(self):
        self.blacklisted_trees.clear()
        print(f"[{self.get_timestamp()}] 🧹 Черный список очищен")
    
    def test_movement(self):
        print(f"[{self.get_timestamp()}] 🧪 Тестируем движение...")
        self.move_to_direction('forward', 2.0)
        time.sleep(0.5)
        self.rotate_camera(90)
        print(f"[{self.get_timestamp()}] ✅ Тест завершен")
    
    def stop(self):
        self.running = False
        self.stop_all_movement()
        print(f"[{self.get_timestamp()}] 🛑 Остановка...")
    
    def get_timestamp(self):
        return time.strftime("%H:%M:%S")
    
    # === СИСТЕМА ДВИЖЕНИЯ ===
    
    def start_key_press(self, key):
        """Начинаем удерживать клавишу"""
        if key not in self.current_keys:
            try:
                pyautogui.keyDown(key)
                self.current_keys.add(key)
                self.is_moving = True
            except Exception as e:
                print(f"[{self.get_timestamp()}] ❌ Ошибка нажатия {key}: {e}")
    
    def stop_key_press(self, key):
        """Прекращаем удерживать клавишу"""
        if key in self.current_keys:
            try:
                pyautogui.keyUp(key)
                self.current_keys.remove(key)
                if not self.current_keys:
                    self.is_moving = False
            except Exception as e:
                print(f"[{self.get_timestamp()}] ❌ Ошибка отпускания {key}: {e}")
    
    def stop_all_movement(self):
        """Останавливаем все движение"""
        for key in list(self.current_keys):
            self.stop_key_press(key)
        self.is_moving = False
    
    def move_to_direction(self, direction, duration=None):
        """Движение в указанном направлении"""
        key_map = {
            'forward': 'w',
            'backward': 's', 
            'left': 'a',
            'right': 'd'
        }
        
        if direction not in key_map:
            return
        
        key = key_map[direction]
        
        if duration:
            # Движение на определенное время
            self.start_key_press(key)
            time.sleep(duration)
            self.stop_key_press(key)
            print(f"[{self.get_timestamp()}] 🚶 Движение {direction} ({duration:.1f}с)")
        else:
            # Начинаем движение (будет остановлено отдельно)
            self.start_key_press(key)
    
    def rotate_camera(self, degrees):
        """Поворот камеры"""
        try:
            pixels = int(degrees * self.rotation_sensitivity)
            pyautogui.moveRel(pixels, 0, duration=0.2)
            print(f"[{self.get_timestamp()}] 🔄 Поворот на {degrees}°")
        except Exception as e:
            print(f"[{self.get_timestamp()}] ❌ Ошибка поворота: {e}")
    
    def navigate_to_tree(self, tree_center, distance):
        """Навигация к дереву"""
        # Останавливаем текущее движение
        self.stop_all_movement()
        
        # Вычисляем направление к дереву
        dx = tree_center[0] - self.screen_center[0]
        dy = tree_center[1] - self.screen_center[1]
        
        # Поворачиваемся к дереву если нужно
        if abs(dx) > 50:
            rotation_angle = dx / 10  # Чувствительность поворота
            rotation_angle = max(-45, min(45, rotation_angle))
            self.rotate_camera(rotation_angle)
            time.sleep(0.3)
        
        # Определяем нужно ли двигаться
        if distance > self.cut_distance:
            # Идем вперед к дереву
            print(f"[{self.get_timestamp()}] 🚶 Идем к дереву (дистанция: {distance:.0f}px)")
            self.move_to_direction('forward', 0.5)
        
        # Корректируем позицию по горизонтали
        if abs(dx) > 30:
            if dx > 0:
                self.move_to_direction('right', 0.2)
            else:
                self.move_to_direction('left', 0.2)
    
    # === ДЕТЕКЦИЯ И АНАЛИЗ ===
    
    def detect_objects(self, frame):
        """Детекция деревьев и срубленных деревьев"""
        try:
            results = self.model(frame, conf=0.3, verbose=False)
            return results[0]
        except Exception as e:
            print(f"[{self.get_timestamp()}] ❌ Ошибка детекции: {e}")
            return None
    
    def analyze_detections(self, results):
        """Анализ детекций с разделением на классы"""
        if results is None or results.boxes is None or len(results.boxes) == 0:
            return [], []
        
        boxes = results.boxes.xyxy.cpu().numpy()
        confidences = results.boxes.conf.cpu().numpy()
        classes = results.boxes.cls.cpu().numpy().astype(int)
        
        trees = []
        cut_trees = []
        
        for box, conf, cls in zip(boxes, confidences, classes):
            if conf < self.confidence:
                continue
            
            x1, y1, x2, y2 = box
            center = ((x1 + x2) / 2, (y1 + y2) / 2)
            distance = math.sqrt(
                (center[0] - self.screen_center[0])**2 + 
                (center[1] - self.screen_center[1])**2
            )
            
            obj_info = {
                'box': box,
                'center': center,
                'distance': distance,
                'confidence': conf,
                'class': cls,
                'class_name': self.class_names.get(cls, 'unknown'),
                'area': (x2 - x1) * (y2 - y1)
            }
            
            if cls == 0:  # tree
                trees.append(obj_info)
            elif cls == 1:  # cut_tree
                cut_trees.append(obj_info)
        
        # Обновляем статистику
        self.trees_detected = len(trees)
        self.cut_trees_detected = len(cut_trees)
        
        return trees, cut_trees
    
    def find_best_target(self, trees):
        """Находим лучшую цель с учетом черного списка"""
        if not trees:
            return None
        
        best_tree = None
        best_score = -1
        
        for tree in trees:
            # Создаем уникальный ID для дерева на основе позиции
            tree_id = f"{int(tree['center'][0]/50)}_{int(tree['center'][1]/50)}"
            
            # Пропускаем деревья из черного списка
            if tree_id in self.blacklisted_trees:
                continue
            
            # Учитываем только деревья в зоне подхода
            if tree['distance'] > self.approach_distance:
                continue
            
            # Комплексная оценка
            distance_score = 1 - (tree['distance'] / self.approach_distance)
            confidence_score = tree['confidence']
            size_score = min(1, tree['area'] / 5000)
            
            total_score = distance_score * 0.5 + confidence_score * 0.3 + size_score * 0.2
            
            if total_score > best_score:
                best_score = total_score
                best_tree = tree.copy()
                best_tree['id'] = tree_id
                best_tree['score'] = total_score
        
        return best_tree
    
    def check_tree_cutting_progress(self, trees, cut_trees):
        """Проверяем прогресс рубки текущего дерева"""
        if not self.current_target_id or not self.target_start_time:
            return True  # Нет текущей цели
        
        # Проверяем таймаут
        cutting_time = time.time() - self.target_start_time
        if cutting_time > self.stuck_timeout:
            print(f"[{self.get_timestamp()}] ⏰ Таймаут рубки дерева {self.current_target_id}")
            self.blacklisted_trees.add(self.current_target_id)
            self.current_target_id = None
            self.target_start_time = None
            print(f"[{self.get_timestamp()}] 🚫 Дерево добавлено в черный список")
            return False
        
        # Проверяем появились ли срубленные деревья рядом с целью
        if cut_trees:
            target_pos = self.tree_tracker.get(self.current_target_id, {}).get('center')
            if target_pos:
                for cut_tree in cut_trees:
                    distance_to_target = math.sqrt(
                        (cut_tree['center'][0] - target_pos[0])**2 + 
                        (cut_tree['center'][1] - target_pos[1])**2
                    )
                    
                    if distance_to_target < 100:  # Срубленное дерево рядом с целью
                        print(f"[{self.get_timestamp()}] ✅ Дерево {self.current_target_id} успешно срублено!")
                        self.trees_cut += 1
                        self.current_target_id = None
                        self.target_start_time = None
                        return True
        
        return True  # Продолжаем рубить
    
    def smart_decision_making(self, trees, cut_trees):
        """Умное принятие решений"""
        # Проверяем прогресс текущей рубки
        if not self.check_tree_cutting_progress(trees, cut_trees):
            return None, "avoiding_stuck_tree"
        
        # Если есть текущая цель, продолжаем её
        if self.current_target_id:
            for tree in trees:
                tree_id = f"{int(tree['center'][0]/50)}_{int(tree['center'][1]/50)}"
                if tree_id == self.current_target_id:
                    tree['id'] = tree_id
                    return tree, "continuing_current_target"
        
        # Ищем новую цель
        target = self.find_best_target(trees)
        if target:
            self.current_target_id = target['id']
            self.target_start_time = time.time()
            self.tree_tracker[target['id']] = target
            return target, "new_target_selected"
        
        return None, "no_suitable_target"
    
    def aim_at_tree(self, tree_center):
        """Точное прицеливание"""
        dx = tree_center[0] - self.screen_center[0]
        dy = tree_center[1] - self.screen_center[1]
        
        distance = math.sqrt(dx**2 + dy**2)
        
        if distance > 10:
            sensitivity = 0.7
            move_x = dx * sensitivity
            move_y = dy * sensitivity
            
            max_move = 100
            move_x = max(-max_move, min(max_move, move_x))
            move_y = max(-max_move, min(max_move, move_y))
            
            try:
                pyautogui.moveRel(int(move_x), int(move_y), duration=0.1)
            except Exception as e:
                pass
    
    def cut_tree(self, tree_info):
        """Рубим дерево"""
        try:
            print(f"[{self.get_timestamp()}] 🪓 Рубим дерево {tree_info['id']}! "
                  f"Время рубки: {time.time() - self.target_start_time:.1f}с")
            
            pyautogui.mouseDown(button='left')
            time.sleep(0.4)
            pyautogui.mouseUp(button='left')
            
        except Exception as e:
            print(f"[{self.get_timestamp()}] ❌ Ошибка рубки: {e}")
    
    def draw_smart_overlay(self, frame, trees, cut_trees, target, decision):
        """Умный оверлей с подробной информацией"""
        overlay = frame.copy()
        
        # Рисуем все деревья
        for tree in trees:
            x1, y1, x2, y2 = tree['box'].astype(int)
            tree_id = f"{int(tree['center'][0]/50)}_{int(tree['center'][1]/50)}"
            
            # Определяем цвет и статус
            if target and tree_id == target.get('id'):
                color = (0, 255, 0)  # Зеленый для цели
                thickness = 4
                status = "TARGET"
            elif tree_id in self.blacklisted_trees:
                color = (0, 0, 255)  # Красный для заблокированных
                thickness = 2
                status = "BLOCKED"
            elif tree['distance'] > self.approach_distance:
                color = (128, 128, 128)  # Серый для далеких
                thickness = 1
                status = "FAR"
            else:
                color = (255, 255, 0)  # Желтый для доступных
                thickness = 2
                status = "OK"
            
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, thickness)
            
            # Информация о дереве
            label = f"{status} {tree['confidence']:.2f}"
            cv2.putText(overlay, label, (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            # Дистанция
            cv2.putText(overlay, f"{tree['distance']:.0f}px", (x1, y2+15), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        
        # Рисуем срубленные деревья
        for cut_tree in cut_trees:
            x1, y1, x2, y2 = cut_tree['box'].astype(int)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 255), 2)  # Голубой
            cv2.putText(overlay, f"CUT {cut_tree['confidence']:.2f}", (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        
        # Прицел и зоны
        cv2.circle(overlay, self.screen_center, 25, (0, 0, 255), 3)
        cv2.line(overlay, (self.screen_center[0]-35, self.screen_center[1]), 
                (self.screen_center[0]+35, self.screen_center[1]), (0, 0, 255), 3)
        cv2.line(overlay, (self.screen_center[0], self.screen_center[1]-35), 
                (self.screen_center[0], self.screen_center[1]+35), (0, 0, 255), 3)
        
        # Зона рубки
        cv2.circle(overlay, self.screen_center, self.cut_distance, (255, 0, 0), 2)
        
        # Зона подхода
        cv2.circle(overlay, self.screen_center, self.approach_distance, (255, 255, 0), 1)
        
        # Статус панель
        y_pos = 30
        
        # Основные статусы
        auto_cut_color = (0, 255, 0) if self.auto_cut else (0, 0, 255)
        auto_nav_color = (0, 255, 0) if self.auto_navigate else (0, 0, 255)
        
        cv2.putText(overlay, f"AUTO-CUT: {'ON' if self.auto_cut else 'OFF'}", 
                   (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.8, auto_cut_color, 2)
        
        y_pos += 30
        cv2.putText(overlay, f"AUTO-NAV: {'ON' if self.auto_navigate else 'OFF'}", 
                   (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.8, auto_nav_color, 2)
        
        # Текущее решение
        y_pos += 30
        cv2.putText(overlay, f"Decision: {decision}", 
                   (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Информация о цели
        if target:
            y_pos += 25
            cutting_time = time.time() - self.target_start_time if self.target_start_time else 0
            cv2.putText(overlay, f"Target: {target['id']} | Time: {cutting_time:.1f}s", 
                       (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Статистика
        y_pos += 25
        cv2.putText(overlay, f"Trees: {len(trees)} | Cut: {len(cut_trees)} | Blacklist: {len(self.blacklisted_trees)}", 
                   (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        y_pos += 20
        session_time = time.time() - self.start_time
        cv2.putText(overlay, f"Session: {session_time:.0f}s | Cut total: {self.trees_cut}", 
                   (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        # Статус движения
        if self.is_moving:
            y_pos += 20
            keys_str = ", ".join(self.current_keys)
            cv2.putText(overlay, f"Moving: {keys_str}", 
                       (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        
        return overlay
    
    def run(self):
        """Основной умный цикл"""
        if not hasattr(self, 'model'):
            print("❌ Модель не загружена!")
            return
        
        print(f"[{self.get_timestamp()}] 🧠 Запуск Smart Tree Cutter...")
        print(f"[{self.get_timestamp()}] 📋 F1 - авто-рубка, F2 - авто-навигация")
        
        while self.running:
            try:
                # Захватываем экран
                screenshot = self.sct.grab(self.monitor)
                frame = np.array(screenshot)
                frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
                
                # Детектируем объекты
                results = self.detect_objects(frame)
                trees, cut_trees = self.analyze_detections(results)
                
                # Принимаем умное решение
                target, decision = self.smart_decision_making(trees, cut_trees)
                
                # Выполняем действия
                if self.auto_cut and target:
                    if target['distance'] <= self.cut_distance:
                        # Рубим дерево
                        self.stop_all_movement()
                        self.aim_at_tree(target['center'])
                        if target['distance'] < 50:
                            self.cut_tree(target)
                    
                    elif self.auto_navigate and target['distance'] <= self.approach_distance:
                        # Идем к дереву
                        self.navigate_to_tree(target['center'], target['distance'])
                
                # Показываем оверлей
                if self.show_overlay:
                    overlay_frame = self.draw_smart_overlay(frame, trees, cut_trees, target, decision)
                    display_frame = cv2.resize(overlay_frame, (1280, 720))
                    cv2.imshow('Smart Tree Cutter - Sons of Forest', display_frame)
                
                # Проверяем клавиши
                key = cv2.waitKey(1) & 0xFF
                if key == 27:  # ESC
                    break
                
                time.sleep(0.1)
                
            except Exception as e:
                print(f"[{self.get_timestamp()}] ❌ Ошибка: {e}")
                time.sleep(1)
        
        self.cleanup()
    
    def cleanup(self):
        """Очистка ресурсов"""
        self.running = False
        self.stop_all_movement()
        cv2.destroyAllWindows()
        
        # Финальная статистика
        session_time = time.time() - self.start_time
        print(f"\n[{self.get_timestamp()}] === ФИНАЛЬНАЯ СТАТИСТИКА ===")
        print(f"Время работы: {session_time:.0f} секунд")
        print(f"Деревьев срублено: {self.trees_cut}")
        print(f"Деревьев в черном списке: {len(self.blacklisted_trees)}")
        if session_time > 0:
            print(f"Эффективность: {(self.trees_cut / session_time * 60):.1f} деревьев/мин")
        print("=" * 50)

def main():
    print("🧠 Smart Tree Cutter для Sons of the Forest")
    print("🎮 Убедитесь что игра запущена в оконном режиме!")
    print("⚠️ Запускайте от имени администратора!")
    
    cutter = SmartTreeCutter()
    
    try:
        cutter.run()
    except KeyboardInterrupt:
        print("\n🛑 Принудительная остановка...")
        if hasattr(cutter, 'cleanup'):
            cutter.cleanup()

if __name__ == "__main__":
    main()
