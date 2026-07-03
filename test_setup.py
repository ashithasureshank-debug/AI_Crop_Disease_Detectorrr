import tensorflow as tf
import cv2
import numpy as np
from PIL import Image
import os
import json

print("Testing AI Crop Disease Detection Setup")
print("=" * 40)

# Test TensorFlow
print("1. Testing TensorFlow...")
try:
    print(f"   TensorFlow version: {tf.__version__}")
    # Create a simple model
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(10, activation='relu', input_shape=(784,)),
        tf.keras.layers.Dense(10, activation='softmax')
    ])
    print("   TensorFlow is working correctly!")
except Exception as e:
    print(f"   Error with TensorFlow: {e}")

# Test OpenCV
print("\n2. Testing OpenCV...")
try:
    print(f"   OpenCV version: {cv2.__version__}")
    # Create a simple image
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    print("   OpenCV is working correctly!")
except Exception as e:
    print(f"   Error with OpenCV: {e}")

# Test PIL
print("\n3. Testing PIL...")
try:
    img = Image.new('RGB', (100, 100), color='red')
    print("   PIL is working correctly!")
except Exception as e:
    print(f"   Error with PIL: {e}")

# Test NumPy
print("\n4. Testing NumPy...")
try:
    arr = np.zeros((10, 10))
    print(f"   NumPy version: {np.__version__}")
    print("   NumPy is working correctly!")
except Exception as e:
    print(f"   Error with NumPy: {e}")

# Test JSON
print("\n5. Testing JSON...")
try:
    test_data = {"test": "data"}
    json_str = json.dumps(test_data)
    print("   JSON is working correctly!")
except Exception as e:
    print(f"   Error with JSON: {e}")

# Check dataset
print("\n6. Checking dataset...")
try:
    dataset_path = "dataset/PlantVillage"
    if os.path.exists(dataset_path):
        classes = os.listdir(dataset_path)
        print(f"   Found {len(classes)} classes in dataset")
        for i, class_name in enumerate(classes[:5]):  # Show first 5 classes
            class_path = os.path.join(dataset_path, class_name)
            if os.path.isdir(class_path):
                images = os.listdir(class_path)
                print(f"     {class_name}: {len(images)} images")
        print("   Dataset is accessible!")
    else:
        print("   Dataset not found!")
except Exception as e:
    print(f"   Error accessing dataset: {e}")

print("\n" + "=" * 40)
print("Setup test completed!")