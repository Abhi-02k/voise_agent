import os
import numpy as np
import librosa
import tensorflow as tf
import gradio as gr

# Load the trained model globally so it's ready when users hit predict
model = tf.keras.models.load_model('deepfake_detector_v1.h5')

def predict_audio(file_path):
    if not file_path:
        return {"Error: No audio provided": 1.0}
        
    try:
        # Preprocessing parameters
        sr = 16000
        n_mels = 128
        max_frames = 128
        hop_length = 512
        # Duration: 2.0 seconds (crop or pad the input audio)
        target_length = int(sr * 2.0)
        
        # Load audio (Gradio saves it to a temp file path)
        y, sr = librosa.load(file_path, sr=sr)
        
        # Pad or truncate audio signal to exactly 2.0 seconds
        if len(y) > target_length:
            y = y[:target_length]
        else:
            y = np.pad(y, (0, max(0, target_length - len(y))))
            
        # Generate Mel-spectrogram
        S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels, hop_length=hop_length)
        S_db = librosa.power_to_db(S, ref=np.max)
        
        # Normalize to [0, 1] so the model focuses on patterns, not volume
        S_db = (S_db - np.min(S_db)) / (np.max(S_db) - np.min(S_db) + 1e-9)
        
        # Ensure shape is exactly 128x128
        if S_db.shape[1] > max_frames:
            S_db = S_db[:, :max_frames]
        elif S_db.shape[1] < max_frames:
            S_db = np.pad(S_db, ((0,0), (0, max(0, max_frames - S_db.shape[1]))))
            
        # Reshape for model input
        input_data = np.expand_dims(S_db, axis=0)      
        input_data = np.expand_dims(input_data, axis=-1) 
        
        # Convert 1-channel spectrogram to 3-channel for MobileNetV2
        input_data = np.repeat(input_data, 3, axis=-1)
        
        # Predict
        score = float(model.predict(input_data, verbose=0)[0][0])
        
        # Return formatted probability string
        percentage = score * 100 if score > 0.5 else (1.0 - score) * 100
        label_text = "AI Generated" if score > 0.5 else "Real Human Voice"
        return f"{percentage:.1f}% Sure this is {label_text}"
        
    except Exception as e:
        return {f"Error processing audio: {str(e)}": 1.0}

# Create Gradio interface
iface = gr.Interface(
    fn=predict_audio,
    inputs=gr.Audio(type="filepath", label="Upload or Record Audio"),
    outputs=gr.Textbox(label="Prediction Result"),
    title="Pro-Grade Deepfake Audio Detector",
    description="Powered by MobileNetV2 and the FoR Database"
)

if __name__ == "__main__":
    # Launch on all network interfaces
    print("Launching Gradio App at http://127.0.0.1:7860")
    iface.launch(server_name="0.0.0.0", server_port=7860, inbrowser=False)
