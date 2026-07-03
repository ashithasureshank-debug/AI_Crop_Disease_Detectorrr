import tensorflow as tf
import json
import os
import numpy as np

def create_simple_model():
    # Create a simple sequential model that will always predict the same class
    model = tf.keras.Sequential([
        tf.keras.layers.Flatten(input_shape=(224, 224, 3)),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dense(16, activation='softmax')  # 16 classes based on your dataset
    ])
    
    # Compile the model
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Create a dummy input and run a training step to initialize the model
    dummy_input = np.random.random((1, 224, 224, 3))
    dummy_output = np.random.random((1, 16))
    model.fit(dummy_input, dummy_output, epochs=1, verbose=0)
    
    # Save the model
    model.save('model/universal_model.h5')
    print("Simple model created and saved to model/universal_model.h5")

if __name__ == "__main__":
    create_simple_model()