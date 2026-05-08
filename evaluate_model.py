import os
import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix, classification_report

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "deepfake_detector_v1.h5")
    
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        return
        
    print("Loading model...")
    model = tf.keras.models.load_model(model_path)
    
    print("Loading data...")
    # Since X_test_final was dynamically created via validation_split in train_final.py,
    # we replicate that exact split here using the same random seed (42).
    X = np.load(os.path.join(base_dir, "X_train_final.npy"))
    y = np.load(os.path.join(base_dir, "y_train_final.npy"))
    
    if len(X.shape) == 3:
        X = np.expand_dims(X, axis=-1)
    if X.shape[-1] == 1:
        X = np.repeat(X, 3, axis=-1)
        
    indices = np.arange(X.shape[0])
    np.random.seed(42)
    np.random.shuffle(indices)
    X = X[indices]
    y = y[indices]
    
    # validation_split=0.2 takes the last 20%
    split_idx = int(len(X) * 0.8)
    X_test = X[split_idx:]
    y_test = y[split_idx:]
    
    print(f"Evaluating on {len(X_test)} unseen test samples...")
    y_pred_probs = model.predict(X_test, verbose=1)
    y_pred = (y_pred_probs > 0.5).astype(int)
    
    print("\n==========================================")
    print("           CONFUSION MATRIX               ")
    print("==========================================")
    # confusion_matrix(y_true, y_pred)
    # format:
    # [[TN, FP],
    #  [FN, TP]]
    cm = confusion_matrix(y_test, y_pred)
    print(f"Real mistakenly labeled as Real (Correct): {cm[0][0]}")
    print(f"Real mistakenly labeled as Fake (False Alarm): {cm[0][1]}")
    print(f"Fake mistakenly labeled as Real (Missed): {cm[1][0]}")
    print(f"Fake mistakenly labeled as Fake (Correct): {cm[1][1]}")
    
    print("\n==========================================")
    print("         CLASSIFICATION REPORT            ")
    print("==========================================")
    print(classification_report(y_test, y_pred, target_names=["Real (Human)", "Fake (AI)"]))
    
    print("\nCleaning up GPU memory...")
    tf.keras.backend.clear_session()
    print("Session completely cleared.")

if __name__ == "__main__":
    main()
