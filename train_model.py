import os
import numpy as np
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, models

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, "processed_data.npy")
    labels_path = os.path.join(base_dir, "labels.npy")

    if not os.path.exists(data_path) or not os.path.exists(labels_path):
        print(f"Error: Could not find {data_path} or {labels_path}")
        print("Please run preprocess.py first.")
        return

    print("Loading preprocessed data...")
    X = np.load(data_path)
    y = np.load(labels_path)

    # The shape of X is currently (samples, 128, 128)
    # Conv2D expects an explicit channel dimension: (samples, 128, 128, 1)
    X = np.expand_dims(X, axis=-1)

    print(f"Data shape: {X.shape}, Labels shape: {y.shape}")

    # Shuffle the data manually so validation_split doesn't grab only one class
    indices = np.arange(X.shape[0])
    np.random.seed(42)
    np.random.shuffle(indices)
    X = X[indices]
    y = y[indices]

    # Build a simple CNN model
    print("Building model...")
    model = models.Sequential([
        # Two Conv2D and MaxPooling2D layers to find features and simplify data
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(X.shape[1], X.shape[2], 1)),
        layers.MaxPooling2D((2, 2)),
        
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        # A Flatten layer and a Dense layer with 'ReLU' activation
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        
        # A final Dense layer with 1 unit and 'sigmoid' activation for binary classification
        layers.Dense(1, activation='sigmoid')
    ])

    # Compile the model
    from tensorflow.keras.optimizers import Adam
    model.compile(optimizer=Adam(learning_rate=0.0001),
                  loss='binary_crossentropy',
                  metrics=['accuracy'])

    model.summary()

    # Train the model for 25 epochs
    print("Training the model...")
    epochs = 25
    # Batch size is automatically chosen, but using a smaller batch size is safer for very small datasets
    batch_size = min(32, max(1, len(X))) 
    
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=5, restore_best_weights=True
    )
    
    history = model.fit(
        X, y, 
        epochs=epochs, 
        batch_size=batch_size,
        validation_split=0.2,
        shuffle=True,
        callbacks=[early_stopping]
    )

    # Save the finished model
    model_save_path = os.path.join(base_dir, "deepfake_detector.h5")
    model.save(model_save_path)
    print(f"Model successfully saved to {model_save_path}")

if __name__ == "__main__":
    main()
