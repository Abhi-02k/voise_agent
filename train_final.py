import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models
from tensorflow.keras.optimizers import Adam

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Clean Project: Delete old models
    print("Cleaning project...")
    for file in os.listdir(base_dir):
        if file.endswith('.h5') or file.endswith('.keras'):
            file_path = os.path.join(base_dir, file)
            try:
                os.remove(file_path)
                print(f"Deleted old model: {file_path}")
            except Exception as e:
                print(f"Warning: Could not delete {file_path}: {e}")
                
    DATA_PATH = r"D:\8gdata\for-2sec\for-2seconds"
    data_path = os.path.join(base_dir, "X_train_final.npy")
    labels_path = os.path.join(base_dir, "y_train_final.npy")

    if not os.path.exists(data_path) or not os.path.exists(labels_path):
        print(f"Error: Could not find {data_path} or {labels_path}")
        return

    print("Loading data...")
    X = np.load(data_path)
    y = np.load(labels_path)

    print(f"Original Data shape: {X.shape}")
    
    # Expand dims to add channel if not present
    if len(X.shape) == 3:
        X = np.expand_dims(X, axis=-1)
        
    # MobileNetV2 pre-trained on ImageNet expects exactly 3 channels.
    # Our spectrograms are 1-channel (grayscale), so we duplicate it across 3 channels.
    if X.shape[-1] == 1:
        print("Converting 1-channel spectrograms to 3-channel for MobileNetV2...")
        X = np.repeat(X, 3, axis=-1)
        
    print(f"Final Data shape: {X.shape}, Labels shape: {y.shape}")

    # Shuffle the data manually so validation_split gets a balanced mix of Real/Fake.
    # Keras validation_split takes the last 20% of data BEFORE shuffling, 
    # and since our data is sequentially loaded (all real then all fake), 
    # skipping this would result in a validation set of 100% Fake samples.
    print("Shuffling data...")
    indices = np.arange(X.shape[0])
    np.random.seed(42)
    np.random.shuffle(indices)
    X = X[indices]
    y = y[indices]

    print("Building MobileNetV2 model...")
    # Load MobileNetV2 without the top classification layer
    base_model = MobileNetV2(
        weights='imagenet', 
        include_top=False, 
        input_shape=(128, 128, 3)
    )

    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.5),
        layers.Dense(1, activation='sigmoid')
    ])

    print("Compiling model...")
    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    model.summary()

    print("Training model...")
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=5, restore_best_weights=True
    )
    
    history = model.fit(
        X, y,
        epochs=40,
        batch_size=32,
        validation_split=0.2,
        shuffle=True,
        callbacks=[early_stopping]
    )
    
    # Print the final training/validation accuracy
    final_acc = history.history['accuracy'][-1]
    final_val_acc = history.history['val_accuracy'][-1]
    print(f"\n----------------------------------------")
    print(f"Final Training Accuracy: {final_acc:.4f}")
    print(f"Final Validation Accuracy: {final_val_acc:.4f}")
    print(f"----------------------------------------\n")

    model_save_path = os.path.join(base_dir, "deepfake_detector_v1.h5")
    model.save(model_save_path)
    print(f"Model successfully saved to {model_save_path}")

if __name__ == "__main__":
    main()
