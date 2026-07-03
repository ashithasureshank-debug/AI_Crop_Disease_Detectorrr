import tensorflow as tf
import json
import os

def create_test_model():
    # Get class names from the dataset
    dataset_path = 'dataset/PlantVillage'
    class_names = os.listdir(dataset_path)
    
    # Create a simple model
    base_model = tf.keras.applications.MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    base_model.trainable = False
    
    x = base_model.output
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    predictions = tf.keras.layers.Dense(len(class_names), activation='softmax')(x)
    
    model = tf.keras.models.Model(inputs=base_model.input, outputs=predictions)
    
    # Compile the model
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Create class indices mapping
    class_indices = {class_name: idx for idx, class_name in enumerate(class_names)}
    
    # Save class indices
    os.makedirs('model', exist_ok=True)
    with open('model/class_indices.json', 'w') as f:
        json.dump(class_indices, f)
    
    # Save the model
    model.save('model/universal_model.h5')
    print(f"Test model created with {len(class_names)} classes")
    print("Class indices saved to model/class_indices.json")

if __name__ == "__main__":
    create_test_model()