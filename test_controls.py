import pyautogui
import time
import keyboard

def test_mouse_control():
    """Тест управления мышью"""
    print("🖱️ Тестируем управление мышью...")
    print("Через 3 секунды мышь начнет двигаться по кругу")
    
    for i in range(3, 0, -1):
        print(f"Запуск через {i}...")
        time.sleep(1)
    
    # Отключаем защиту
    pyautogui.FAILSAFE = False
    
    # Двигаем мышь по кругу
    center_x, center_y = pyautogui.position()
    
    for angle in range(0, 360, 10):
        if keyboard.is_pressed('esc'):
            break
        
        import math
        x = center_x + 50 * math.cos(math.radians(angle))
        y = center_y + 50 * math.sin(math.radians(angle))
        
        pyautogui.moveTo(x, y, duration=0.1)
    
    print("✅ Тест мыши завершен!")

def test_clicking():
    """Тест кликов"""
    print("🖱️ Тестируем клики...")
    print("Через 3 секунды начнется серия кликов")
    
    for i in range(3, 0, -1):
        print(f"Запуск через {i}...")
        time.sleep(1)
    
    # Делаем несколько кликов
    for i in range(5):
        if keyboard.is_pressed('esc'):
            break
        
        print(f"Клик {i+1}")
        pyautogui.click()
        time.sleep(0.5)
    
    print("✅ Тест кликов завершен!")

def test_hotkeys():
    """Тест горячих клавиш"""
    print("⌨️ Тестируем горячие клавиши...")
    print("Нажмите F1-F6 для тестирования")
    print("ESC для выхода")
    
    def on_f1():
        print("🔥 F1 нажата!")
    
    def on_f2():
        print("🔥 F2 нажата!")
    
    def on_f3():
        print("🔥 F3 нажата!")
    
    keyboard.add_hotkey('f1', on_f1)
    keyboard.add_hotkey('f2', on_f2)
    keyboard.add_hotkey('f3', on_f3)
    
    keyboard.wait('esc')
    print("✅ Тест горячих клавиш завершен!")

def main():
    print("🧪 Тестирование управления")
    print("1 - Тест мыши")
    print("2 - Тест кликов") 
    print("3 - Тест горячих клавиш")
    
    choice = input("Выберите тест (1-3): ")
    
    if choice == '1':
        test_mouse_control()
    elif choice == '2':
        test_clicking()
    elif choice == '3':
        test_hotkeys()
    else:
        print("Неверный выбор!")

if __name__ == "__main__":
    main()
