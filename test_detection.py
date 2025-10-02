import cv2
import numpy as np
from ultralytics import YOLO
import mss
import os

def test_model():
    # Проверяем модель
    model_path = 'runs/detect/train/weights/best.pt'
    if not os.path.exists(model_path):
        print("❌ Модель не найдена! Сначала обучите модель.")
        return
    
    print("🌲 Загружаем модель...")
    model = YOLO(model_path)
    
    # Настройки захвата экрана
    sct = mss.mss()
    monitor = {"top": 0, "left": 0, "width": 1920, "height": 1080}
    
    print("🎮 Тестируем детекцию деревьев...")
    print("Нажмите 'q' для выхода")
    
    while True:
        # Захватываем экран
        screenshot = sct.grab(monitor)
        frame = np.array(screenshot)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        
        # Детектируем деревья
        results = model(frame, conf=0.5, verbose=False)
        
        # Рисуем результаты
        annotated_frame = results[0].plot()
        
        # Показываем количество найденных деревьев
        tree_count = len(results[0].boxes) if results[0].boxes is not None else 0
        cv2.putText(annotated_frame, f"Trees found: {tree_count}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Уменьшаем для показа
        display_frame = cv2.resize(annotated_frame, (1280, 720))
        cv2.imshow('Sons of Forest - Tree Detection', display_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cv2.destroyAllWindows()
    print("✅ Тест завершен!")

if __name__ == "__main__":
    test_model()
