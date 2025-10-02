import cv2
import numpy as np
from ultralytics import YOLO
import time
import mss

class SimpleTreeAI:
    def __init__(self):
        # Загружаем обученную модель
        self.model = YOLO('runs/detect/tree_model/weights/best.pt')
        self.sct = mss.mss()
        self.monitor = {"top": 0, "left": 0, "width": 1920, "height": 1080}
        
        print("🌲 Tree AI загружен!")
        print("Нажмите 'q' для выхода")
    
    def run(self):
        while True:
            # Захватываем экран
            screenshot = self.sct.grab(self.monitor)
            frame = np.array(screenshot)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
            
            # Детектируем деревья
            results = self.model(frame, conf=0.5)
            
            # Рисуем результаты
            annotated_frame = results[0].plot()
            
            # Уменьшаем для показа
            display_frame = cv2.resize(annotated_frame, (1280, 720))
            cv2.imshow('Tree Detection Test', display_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cv2.destroyAllWindows()

if __name__ == "__main__":
    ai = SimpleTreeAI()
    ai.run()
