import os
import cv2
import numpy as np
from ultralytics import YOLO
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')

# Manually define class names since ONNX model does not retain them
class_names = {
    0: "Aquatic Plant",
    1: "Camera",
    2: "Conch-Shell",
    3: "Fish",
    4: "Fishes",
    5: "Pluco",
    6: "Shark",
    7: "Temperature Sensor",
    8: "Water-Pump",
    9: "Water-filter",
    10: "betta",
}

def test_original_model():
    """Test the original YOLOv8 model on images"""
    try:
        print("Loading original YOLOv8 model...")
        model = YOLO('best.onnx')  # ONNX model won't have .names
        
        # Get all images in the current directory
        image_files = [f for f in os.listdir('.') if f.endswith(('.jpg', '.jpeg', '.png'))]
        
        # Create results directory if it doesn't exist
        os.makedirs('results_original', exist_ok=True)
        
        for img_path in image_files:
            print(f"Processing {img_path}...")
            results = model(img_path, conf=0.5)
            
            for r in results:
                im_array = r.plot()
                result_path = os.path.join('results_original', f'result_{img_path}')
                cv2.imwrite(result_path, im_array)
                print(f"Saved result to {result_path}")
                
                boxes = r.boxes
                if len(boxes) > 0:
                    print(f"Found {len(boxes)} objects in {img_path}:")
                    for box in boxes:
                        cls = int(box.cls[0])
                        conf = float(box.conf[0])
                        label = class_names.get(cls, f"Class {cls}")
                        print(f"  Class: {label}, Confidence: {conf:.2f}")
                else:
                    print(f"No objects detected in {img_path}")
        
        print("Testing completed successfully!")
    except Exception as e:
        print(f"Error during testing: {e}")
        raise

if __name__ == "__main__":
    test_original_model()
