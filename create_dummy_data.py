import os
import numpy as np
import soundfile as sf

def generate_dummy_audio(filename, duration=3.0, sr=22050, is_fake=False):
    t = np.linspace(0, duration, int(sr * duration), False)
    if is_fake:
        # Generate some noise + sine wave
        audio = 0.5 * np.sin(2 * np.pi * 440 * t) + 0.5 * np.random.normal(0, 0.1, len(t))
    else:
        # Generate pure sine wave
        audio = 0.5 * np.sin(2 * np.pi * 220 * t)
        
    sf.write(filename, audio, sr)

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    real_dir = os.path.join(base_dir, "data", "real")
    fake_dir = os.path.join(base_dir, "data", "fake")
    os.makedirs(real_dir, exist_ok=True)
    os.makedirs(fake_dir, exist_ok=True)

    for i in range(1000):
        generate_dummy_audio(os.path.join(real_dir, f"real_dummy_{i}.wav"), is_fake=False)
        generate_dummy_audio(os.path.join(fake_dir, f"fake_dummy_{i}.wav"), is_fake=True)

    print("Created dummy data for testing.")

if __name__ == "__main__":
    main()
