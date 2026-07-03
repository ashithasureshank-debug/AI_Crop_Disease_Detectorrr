import tensorflow as tf
import json
import os
import numpy as np

def create_dummy_model():
    # Get class names from the dataset
    dataset_path = 'dataset/PlantVillage'
    class_names = [d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d))]
    
    print(f"Found {len(class_names)} classes: {class_names[:5]}...")
    
    # Create class indices mapping
    class_indices = {class_name: idx for idx, class_name in enumerate(class_names)}
    
    # Save class indices
    os.makedirs('model', exist_ok=True)
    with open('model/class_indices.json', 'w') as f:
        json.dump(class_indices, f)
    
    print(f"Class indices saved to model/class_indices.json")
    print(f"Classes: {list(class_indices.keys())[:5]}...")

if __name__ == "__main__":
    create_dummy_model()