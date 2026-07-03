import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import os
import matplotlib.pyplot as plt
import numpy as np
import json

# Set random seeds for reproducibility
tf.random.set_seed(42)
np.random.seed(42)

def create_model(num_classes):
    """
    Create a CNN model using MobileNetV2 as base with transfer learning
    
    Args:
        num_classes (int): Number of disease classes
    
    Returns:
        model: Compiled Keras model
    """
    # Load pre-trained MobileNetV2 without top layers
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    
    # Freeze base model layers
    base_model.trainable = False
    
    # Add custom classification head
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.2)(x)
    predictions = Dense(num_classes, activation='softmax')(x)
    
    # Create the model
    model = Model(inputs=base_model.input, outputs=predictions)
    
    # Compile the model
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def prepare_data_generators(train_dir, batch_size=32, validation_split=0.2):
    """
    Prepare data generators for training and validation
    
    Args:
        train_dir (str): Path to training data directory
        batch_size (int): Batch size for training
        validation_split (float): Fraction of data to use for validation
    
    Returns:
        tuple: Training and validation generators
    """
    # Data augmentation for training set
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest',
        validation_split=validation_split
    )
    
    # Only rescaling for validation set
    val_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=validation_split
    )
    
    # Create training generator
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(224, 224),
        batch_size=batch_size,
        class_mode='categorical',
        subset='training'
    )
    
    # Create validation generator
    validation_generator = val_datagen.flow_from_directory(
        train_dir,
        target_size=(224, 224),
        batch_size=batch_size,
        class_mode='categorical',
        subset='validation'
    )
    
    return train_generator, validation_generator

def plot_training_history(history):
    """
    Plot training history (accuracy and loss)
    
    Args:
        history: Training history object
    """
    # Plot training & validation accuracy
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'])
    plt.plot(history.history['val_accuracy'])
    plt.title('Model Accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='upper left')
    
    # Plot training & validation loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.title('Model Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='upper left')
    
    plt.tight_layout()
    plt.savefig('training_history.png')
    plt.show()

def main():
    # Define paths
    dataset_dir = 'dataset/PlantVillage'
    model_save_path = 'model/universal_model.h5'
    
    # Create model directory if it doesn't exist
    os.makedirs('model', exist_ok=True)
    
    # Prepare data generators
    print("Preparing data generators...")
    train_generator, validation_generator = prepare_data_generators(dataset_dir)
    
    # Get number of classes
    num_classes = train_generator.num_classes
    class_indices = train_generator.class_indices
    
    # Save class indices for later use
    with open('model/class_indices.json', 'w') as f:
        json.dump(class_indices, f)
    
    print(f"Number of classes: {num_classes}")
    print(f"Class indices: {class_indices}")
    
    # Create model
    print("Creating model...")
    model = create_model(num_classes)
    
    # Display model architecture
    model.summary()
    
    # Define callbacks
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True
    )
    
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.2,
        patience=3,
        min_lr=1e-7
    )
    
    # Train the model
    print("Training model...")
    history = model.fit(
        train_generator,
        epochs=20,
        validation_data=validation_generator,
        callbacks=[early_stopping, reduce_lr],
        verbose=1
    )
    
    # Plot training history
    print("Plotting training history...")
    plot_training_history(history)
    
    # Save the model
    print(f"Saving model to {model_save_path}...")
    model.save(model_save_path)
    
    # Evaluate the model
    print("Evaluating model...")
    test_loss, test_accuracy = model.evaluate(validation_generator)
    print(f"Test accuracy: {test_accuracy:.4f}")
    print(f"Test loss: {test_loss:.4f}")
    
    print("Training completed successfully!")

if __name__ == "__main__":
    main()