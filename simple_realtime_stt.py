#!/usr/bin/env python3
"""
Simple command-line real-time speech-to-text for testing
No GUI - just command line output
"""

import torch
import numpy as np
import sounddevice as sd
import queue
import threading
import time
from transformers import pipeline
import warnings
warnings.filterwarnings("ignore")

# Model paths
SINHALA_MODEL_PATH = "openai/whisper-small"
ENGLISH_MODEL_PATH = "openai/whisper-large-v3"

# Audio settings
SAMPLE_RATE = 16000
CHUNK_DURATION = 3.0
SILENCE_THRESHOLD = 0.001  # More sensitive
MIN_AUDIO_LENGTH = 0.8  # Minimum speech length
MAX_AUDIO_LENGTH = 15.0  # Maximum to prevent overflow
SILENCE_CHUNKS_LIMIT = 15  # Process after this many silent chunks

class SimpleRealTimeSTT:
    def __init__(self):
        self.pipe_si = None
        self.pipe_en = None
        self.audio_queue = queue.Queue()
        self.is_recording = False
        self.audio_buffer = []
        self.silence_counter = 0
        
    def load_models(self):
        """Load Whisper models"""
        device = 0 if torch.cuda.is_available() else "cpu"
        torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        
        print(f"🚀 Loading models on: {'GPU' if torch.cuda.is_available() else 'CPU'}")
        
        try:
            print("📥 Loading Sinhala model...")
            self.pipe_si = pipeline(
                "automatic-speech-recognition",
                model=SINHALA_MODEL_PATH,
                torch_dtype=torch_dtype,
                device=device,
            )
            print("✅ Sinhala model loaded")
        except Exception as e:
            print(f"❌ Sinhala model error: {e}")
            return False
            
        try:
            print("📥 Loading English model...")
            self.pipe_en = pipeline(
                "automatic-speech-recognition", 
                model=ENGLISH_MODEL_PATH,
                torch_dtype=torch_dtype,
                device=device,
            )
            print("✅ English model loaded")
        except Exception as e:
            print(f"❌ English model error: {e}")
            return False
            
        return True
    
    def detect_sinhala_content(self, text):
        """Check for Sinhala characters"""
        sinhala_chars = ['අ', 'ආ', 'ඇ', 'ඈ', 'ඉ', 'ඊ', 'උ', 'ඌ', 'ඍ', 'ඎ', 'ඏ', 'ඐ', 'එ', 'ඒ', 'ඓ', 'ඔ', 'ඕ', 'ඖ',
                         'ක', 'ග', 'ඟ', 'ච', 'ජ', 'ඤ', 'ට', 'ඩ', 'ණ', 'ත', 'ද', 'න', 'ප', 'බ', 'ම', 'ය', 'ර', 'ල',
                         'ව', 'ස', 'හ', 'ළ', 'ෆ', '්', 'ා', 'ි', 'ී', 'ු', 'ූ', 'ෘ', 'ෙ', 'ේ', 'ො', 'ෝ', 'ෞ', 'ං', 'ඃ']
        return any(char in text for char in sinhala_chars)
    
    def transcribe_audio(self, audio_data):
        """Transcribe using both models"""
        if len(audio_data) < int(MIN_AUDIO_LENGTH * SAMPLE_RATE):
            return None
            
        # Check length before processing
        duration = len(audio_data) / SAMPLE_RATE
        if duration > 30.0:  # Whisper's limit
            print(f"⚠️ Audio too long ({duration:.1f}s), truncating to 30s")
            audio_data = audio_data[:30 * SAMPLE_RATE]
        
        # Normalize audio
        audio_data = audio_data.astype(np.float32)
        if np.max(np.abs(audio_data)) > 0:
            audio_data = audio_data / np.max(np.abs(audio_data))
        
        print(f"🎯 Transcribing {len(audio_data)/SAMPLE_RATE:.1f}s of audio...")
        
        # Try both models
        text_si = ""
        text_en = ""
        
        try:
            result_si = self.pipe_si(
                audio_data, 
                generate_kwargs={
                    "language": "sinhalese", 
                    "task": "transcribe",
                    "return_timestamps": False
                }
            )
            text_si = result_si["text"].strip()
        except Exception as e:
            print(f"⚠️ Sinhala error: {e}")
            text_si = ""
        
        try:
            result_en = self.pipe_en(
                audio_data, 
                generate_kwargs={
                    "language": "english", 
                    "task": "transcribe",
                    "return_timestamps": False
                }
            )
            text_en = result_en["text"].strip()
        except Exception as e:
            print(f"⚠️ English error: {e}")
            text_en = ""
        
        # Fusion logic
        len_si = len(text_si.split())
        len_en = len(text_en.split())
        has_sinhala = self.detect_sinhala_content(text_si)
        
        if has_sinhala and len_si > 2:
            chosen = "Sinhala"
            result = text_si
        elif len_si > len_en + 3:
            chosen = "Sinhala" 
            result = text_si
        elif len_en > len_si + 2:
            chosen = "English"
            result = text_en
        elif len_en > 0:
            chosen = "English"
            result = text_en
        else:
            chosen = "Sinhala"
            result = text_si
            
        return result, chosen, text_si, text_en
    
    def audio_callback(self, indata, frames, time, status):
        """Audio input callback"""
        if not self.is_recording:
            return
            
        audio_chunk = np.mean(indata, axis=1) if len(indata.shape) > 1 and indata.shape[1] > 1 else indata.flatten()
        audio_level = np.sqrt(np.mean(audio_chunk**2))
        
        # Debug: Show audio levels
        if not hasattr(self, 'level_counter'):
            self.level_counter = 0
        self.level_counter += 1
        
        if self.level_counter % 50 == 0:  # Every ~1.5 seconds
            bar = "█" * int(audio_level * 50) + "░" * (50 - int(audio_level * 50))
            current_length = len(self.audio_buffer) / SAMPLE_RATE if self.audio_buffer else 0
            print(f"\r🎵 [{bar}] {audio_level:.4f} | Buffer: {current_length:.1f}s", end="")
        
        if audio_level > SILENCE_THRESHOLD:
            self.audio_buffer.extend(audio_chunk)
            self.silence_counter = 0
            if len(self.audio_buffer) == len(audio_chunk):  # First speech chunk
                print(f"\n🎤 Speech started!")
        else:
            # Add chunk to buffer even during silence (helps with speech boundaries)
            if len(self.audio_buffer) > 0:
                self.audio_buffer.extend(audio_chunk)
            self.silence_counter += 1
        
        # Check if we should process the audio
        buffer_length = len(self.audio_buffer) / SAMPLE_RATE if self.audio_buffer else 0
        
        should_process = False
        
        # Process if we have minimum length and enough silence
        if buffer_length >= MIN_AUDIO_LENGTH and self.silence_counter >= SILENCE_CHUNKS_LIMIT:
            should_process = True
            reason = f"Silence detected after {buffer_length:.1f}s"
            
        # Process if buffer is getting too long (prevent overflow)
        elif buffer_length >= MAX_AUDIO_LENGTH:
            should_process = True
            reason = f"Max length reached: {buffer_length:.1f}s"
        
        if should_process and len(self.audio_buffer) > 0:
            audio_data = np.array(self.audio_buffer.copy())
            self.audio_buffer.clear()
            self.silence_counter = 0
            print(f"\n🎯 Processing: {reason}")
            self.audio_queue.put(audio_data)
    
    def run(self):
        """Main run loop"""
        print("🎯 Simple Real-time Speech-to-Text")
        print("=" * 50)
        
        if not self.load_models():
            print("❌ Failed to load models")
            return
        
        print("\n🎤 Starting microphone...")
        self.is_recording = True
        
        # Start audio stream
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            callback=self.audio_callback,
            blocksize=int(CHUNK_DURATION * SAMPLE_RATE / 10),
            dtype='float32'
        ):
            print("✅ Microphone active! Speak now...")
            print("Press Ctrl+C to stop\n")
            
            try:
                while True:
                    if not self.audio_queue.empty():
                        audio_data = self.audio_queue.get()
                        
                        result = self.transcribe_audio(audio_data)
                        if result:
                            final_text, chosen, sinhala_text, english_text = result
                            
                            print(f"🎯 ({chosen}): {final_text}")
                            if len(sinhala_text) > 0 and len(english_text) > 0:
                                print(f"   SI: {sinhala_text}")
                                print(f"   EN: {english_text}")
                            print("-" * 50)
                    
                    time.sleep(0.1)
                    
            except KeyboardInterrupt:
                print("\n🛑 Stopping...")
                self.is_recording = False

if __name__ == "__main__":
    stt = SimpleRealTimeSTT()
    stt.run()