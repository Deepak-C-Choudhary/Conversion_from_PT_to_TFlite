import os
import cv2
import numpy as np
import tensorflow as tf
from ultralytics import YOLO
import warnings
import yaml
import shutil

# Suppress warnings
warnings.filterwarnings('ignore')

def load_class_names(yaml_path='data.yaml'):
    """Load class names from YAML file"""
    with open(yaml_path, 'r') as f:
        data = yaml.safe_load(f)
        return data['names']

def export_to_tflite():
    """Export YOLOv8 model to TFLite format"""
    try:
        print("Starting model export...")
        # Load the YOLO model
        model = YOLO('best.pt')
        
        # First export to ONNX
        print("Exporting to ONNX format...")
        model.export(format='onnx', imgsz=640)
        
        # Then convert ONNX to TFLite
        print("Converting ONNX to TFLite...")
        import onnx2tf
        onnx2tf.convert(
            input_onnx_file_path="best.onnx",
            output_folder_path="best_tflite",
            output_integer_quantized_tflite=True,
            quant_type='per-tensor'
        )
        print("Model exported to TFLite format successfully!")
    except Exception as e:
        print(f"Error during export: {e}")
        raise

def test_tflite_model(model_path, image_paths, class_names):
    # Load the TFLite model
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()

    # Get input and output details
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    print(f"\nModel input details: {input_details}")
    print(f"Model output details: {output_details}")

    # Create results directory
    model_name = os.path.basename(model_path).split('.')[0]
    results_dir = f"results_{model_name}"
    os.makedirs(results_dir, exist_ok=True)

    # Process each image
    for image_path in image_paths:
        print(f"\nProcessing {image_path}...")
        
        # Load and preprocess image
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (640, 640))
        image = image.astype(np.float32) / 255.0
        image = np.expand_dims(image, axis=0)

        # Handle input quantization if needed
        if input_details[0]['dtype'] in [np.int8, np.int16]:
            scale, zero_point = input_details[0]['quantization']
            image = image / scale + zero_point
            image = image.astype(input_details[0]['dtype'])
        
        # Set input tensor
        interpreter.set_tensor(input_details[0]['index'], image)
        
        # Run inference
        interpreter.invoke()
        
        # Get output tensor
        output = interpreter.get_tensor(output_details[0]['index'])
        print(f"Output shape: {output.shape}")
        print(f"Output min: {output.min()}, max: {output.max()}, mean: {output.mean()}")

        # Handle output dequantization if needed
        if output_details[0]['dtype'] in [np.int8, np.int16]:
            scale, zero_point = output_details[0]['quantization']
            output = (output.astype(np.float32) - zero_point) * scale

        # Process YOLOv8 output format
        # First 4 values are box coordinates (x, y, w, h)
        # Next value is confidence score
        # Remaining values are class scores
        boxes = output[0, :4, :]  # Shape: (4, 8400)
        confidences = output[0, 4, :]  # Shape: (8400,)
        class_scores = output[0, 5:, :]  # Shape: (10, 8400)

        print(f"Confidence scores min: {confidences.min()}, max: {confidences.max()}, mean: {confidences.mean()}")
        print(f"Class scores min: {class_scores.min()}, max: {class_scores.max()}, mean: {class_scores.mean()}")

        # Apply confidence threshold (lowered to 0.05)
        confidence_threshold = 0.05
        mask = confidences > confidence_threshold
        
        if not np.any(mask):
            print(f"No objects detected in {image_path}\n")
            continue

        # Get detections above threshold
        boxes = boxes[:, mask]
        confidences = confidences[mask]
        class_scores = class_scores[:, mask]

        # Get class predictions
        class_ids = np.argmax(class_scores, axis=0)
        class_confidences = np.max(class_scores, axis=0)

        # Draw detections
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]

        for i in range(len(confidences)):
            box = boxes[:, i]
            x, y, w_box, h_box = box
            x = int(x * w)
            y = int(y * h)
            w_box = int(w_box * w)
            h_box = int(h_box * h)

            # Draw bounding box
            cv2.rectangle(image, (x, y), (x + w_box, y + h_box), (0, 255, 0), 2)

            # Draw label
            class_id = class_ids[i]
            confidence = confidences[i]
            class_confidence = class_confidences[i]
            label = f"{class_names[class_id]}: {confidence:.2f} ({class_confidence:.2f})"
            cv2.putText(image, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # Save result
        result_path = os.path.join(results_dir, os.path.basename(image_path))
        cv2.imwrite(result_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        print(f"Saved result to {result_path}")

    print(f"\nTesting completed successfully for {model_path}!")

def test_all_models():
    """Test all exported TFLite models"""
    # List of all TFLite models to test
    models = [
        "best_tflite/best_float32.tflite",
        "best_tflite/best_float16.tflite",
        "best_tflite/best_dynamic_range_quant.tflite",
        "best_tflite/best_integer_quant.tflite",
        "best_tflite/best_full_integer_quant.tflite",
        "best_tflite/best_integer_quant_with_int16_act.tflite",
        "best_tflite/best_full_integer_quant_with_int16_act.tflite"
    ]
    
    # Get all jpg images in the current directory
    image_paths = [f for f in os.listdir('.') if f.endswith('.jpg')]
    print(f"Found {len(image_paths)} images to test: {image_paths}")
    
    # Clean up old results directories
    for model_path in models:
        model_name = os.path.splitext(os.path.basename(model_path))[0]
        results_dir = f"results_{model_name}"
        if os.path.exists(results_dir):
            for file in os.listdir(results_dir):
                os.remove(os.path.join(results_dir, file))
            os.rmdir(results_dir)
    
    # Test each model
    for model_path in models:
        if os.path.exists(model_path):
            test_tflite_model(model_path, image_paths, load_class_names())
        else:
            print(f"Model not found: {model_path}")

if __name__ == "__main__":
    # Clean up existing results directories
    for dir_name in ['results_float32', 'results_float16', 'results_dynamic_range', 
                    'results_integer_quant', 'results_full_integer_quant', 'results_integer_quant_with_int16_act',
                    'results_full_integer_quant_with_int16_act']:
        if os.path.exists(dir_name):
            shutil.rmtree(dir_name)
    
    # Export and test models
    export_to_tflite()
    test_all_models() 