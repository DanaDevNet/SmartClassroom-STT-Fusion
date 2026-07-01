#!/usr/bin/env python3
"""
Minimal Speech Test - Record 3 seconds and transcribe
"""

import sounddevice as sd
import numpy as np
import torch
from transformers import pipeline
import warnings
warnings.filterwarnings("ignore")

def test_speech_recognition():
    """Record 3 seconds and transcribe with both models"""
    print("🎤 Minimal Speech Test")
    print("=" * 40)
    
    # Load one model first for testing
    print("📥 Loading Sinhala model...")
    try:
        device = 0 if torch.cuda.is_available() else "cpu"
        torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        
        pipe_si = pipeline(
            "automatic-speech-recognition",
            model="openai/whisper-small",
            torch_dtype=torch_dtype,
            device=device,
        )
        print("✅ Model loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return
    
    # Record audio
    print("\\n🎙️ Recording for 3 seconds...")
    print("Say something in Sinhala or English:")
    print("3...")
    import time
    time.sleep(1)
    print("2...")  
    time.sleep(1)
    print("1...")
    time.sleep(1)
    print("🔴 Recording NOW!")
    
    sample_rate = 16000
    duration = 3
    
    try:
        # Record audio
        audio_data = sd.rec(
            int(duration * sample_rate), 
            samplerate=sample_rate, 
            channels=1, 
            dtype='float32'
        )
        sd.wait()  # Wait for recording to complete
        
        # Check audio level
        audio_level = np.sqrt(np.mean(audio_data**2))
        print(f"\\n📊 Audio level: {audio_level:.4f}")
        
        if audio_level < 0.001:
            print("❌ No audio detected! Please check microphone permissions.")
            return
        
        # Normalize audio
        audio_data = audio_data.flatten()
        audio_data = audio_data / (np.max(np.abs(audio_data)) + 1e-8)
        
        print("🎯 Transcribing...")
        
        # Transcribe
        result = pipe_si(
            audio_data,
            generate_kwargs={"language": "sinhalese", "task": "transcribe"}
        )
        
        transcription = result["text"].strip()
        
        print("\\n" + "=" * 40)
        print("📝 TRANSCRIPTION RESULT:")
        print("=" * 40)
        print(f'"{transcription}"')
        print("=" * 40)
        
        if transcription and len(transcription.split()) > 0:
            print("\\n✅ SUCCESS! Speech-to-text is working!")
        else:
            print("\\n⚠️ Empty result - try speaking louder or closer to microphone")
            
    except Exception as e:
        print(f"❌ Error during recording/transcription: {e}")

if __name__ == "__main__":
    test_speech_recognition()