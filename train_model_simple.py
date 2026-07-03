import tensorflow as tf
import os
import json

def create_simple_model(num_classes):
    """Create a simple CNN model for testing"""
    # Load pre-trained MobileNetV2 without top layers
    base_model = tf.keras.applications.MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    
    # Freeze base model layers
    base_model.trainable = False
    
    # Add custom classification head
    x = base_model.output
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    predictions = tf.keras.layers.Dense(num_classes, activation='softmax')(x)
    
    # Create the model
    model = tf.keras.models.Model(inputs=base_model.input, outputs=predictions)
    
    # Compile the model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def prepare_simple_data_generators(train_dir, batch_size=32):
    """Prepare simple data generators for testing"""
    # Simple data generators without augmentation for faster testing
    datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2
    )
    
    # Create training generator
    train_generator = datagen.flow_from_directory(
        train_dir,
        target_size=(224, 224),
        batch_size=batch_size,
        class_mode='categorical',
        subset='training'
    )
    
    # Create validation generator
    validation_generator = datagen.flow_from_directory(
        train_dir,
        target_size=(224, 224),
        batch_size=batch_size,
        class_mode='categorical',
        subset='validation'
    )
    
    return train_generator, validation_generator

def main():
    # Define paths
    dataset_dir = 'dataset/PlantVillage'
    model_save_path = 'model/universal_model.h5'
    
    # Create model directory if it doesn't exist
    os.makedirs('model', exist_ok=True)
    
    print("Preparing data generators...")
    train_generator, validation_generator = prepare_simple_data_generators(dataset_dir, batch_size=16)
    
    # Get number of classes
    num_classes = train_generator.num_classes
    class_indices = train_generator.class_indices
    
    print(f"Number of classes: {num_classes}")
    print("Class indices:", class_indices)
    
    # Save class indices for later use
    with open('model/class_indices.json', 'w') as f:
        json.dump(class_indices, f)
    
    # Create model
    print("Creating model...")
    model = create_simple_model(num_classes)
    
    # Display model architecture
    model.summary()
    
    # Train the model for just 2 epochs for testing
    print("Training model for 2 epochs...")
    history = model.fit(
        train_generator,
        epochs=2,
        validation_data=validation_generator,
        verbose=1
    )
    
    # Save the model
    print(f"Saving model to {model_save_path}...")
    model.save(model_save_path)
    
    # Evaluate the model
    print("Evaluating model...")
    test_loss, test_accuracy = model.evaluate(validation_generator)
    print(f"Test accuracy: {test_accuracy:.4f}")
    print(f"Test loss: {test_loss:.4f}")
    
    print("Simple training completed successfully!")

if __name__ == "__main__":
    main()