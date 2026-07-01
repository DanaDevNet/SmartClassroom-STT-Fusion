#!/usr/bin/env python3
"""
Fast Responsive Speech-to-Text with Smart Voice Activity Detection
Optimized for quick response and accurate language detection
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

# Optimized audio settings for fast response
SAMPLE_RATE = 16000
CHUNK_SIZE = int(0.1 * SAMPLE_RATE)  # 100ms chunks for responsiveness
SILENCE_THRESHOLD = 0.002  # Adaptive threshold
MIN_SPEECH_DURATION = 1.0  # Minimum 1 second of speech
MAX_SPEECH_DURATION = 8.0  # Maximum 8 seconds before processing
SILENCE_DURATION = 1.0    # 1 second of silence to trigger processing
NOISE_GATE_LEVEL = 0.001  # Filter out very low noise

class FastRealTimeSTT:
    def __init__(self):
        self.pipe_si = None
        self.pipe_en = None
        self.audio_queue = queue.Queue()
        self.is_recording = False
        
        # Voice Activity Detection
        self.speech_buffer = []
        self.silence_chunks = 0
        self.speech_chunks = 0
        self.is_speaking = False
        self.background_noise_level = 0.001
        
        # Performance tracking
        self.last_process_time = 0
        
    def load_models(self):
        """Load optimized Whisper models"""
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
        """Advanced Sinhala character detection"""
        if not text:
            return False
            
        sinhala_chars = set(['අ', 'ආ', 'ඇ', 'ඈ', 'ඉ', 'ඊ', 'උ', 'ඌ', 'ඍ', 'ඎ', 'ඏ', 'ඐ', 'එ', 'ඒ', 'ඓ', 'ඔ', 'ඕ', 'ඖ',
                            'ක', 'ග', 'ඟ', 'ච', 'ජ', 'ඤ', 'ට', 'ඩ', 'ණ', 'ත', 'ද', 'න', 'ප', 'බ', 'ම', 'ය', 'ර', 'ල',
                            'ව', 'ස', 'හ', 'ළ', 'ෆ', '්', 'ා', 'ි', 'ී', 'ු', 'ූ', 'ෘ', 'ෙ', 'ේ', 'ො', 'ෝ', 'ෞ', 'ං', 'ඃ'])
        
        sinhala_count = sum(1 for char in text if char in sinhala_chars)
        total_chars = len([c for c in text if c.isalpha()])
        
        if total_chars == 0:
            return False
            
        sinhala_ratio = sinhala_count / total_chars
        return sinhala_ratio > 0.3  # At least 30% Sinhala characters
    
    def smart_fusion(self, text_si, text_en):
        """Smart language fusion with quality scoring"""
        if not text_si and not text_en:
            return "", "None", "", ""
        
        # Clean up texts
        text_si = text_si.strip()
        text_en = text_en.strip()
        
        # Word counts
        words_si = len(text_si.split()) if text_si else 0
        words_en = len(text_en.split()) if text_en else 0
        
        # Quality indicators
        has_sinhala = self.detect_sinhala_content(text_si)
        
        # Check for repetitive patterns (indicates poor transcription)
        def is_repetitive(text):
            if not text or len(text.split()) < 3:
                return False
            words = text.split()
            if len(set(words)) < len(words) * 0.5:  # More than 50% repeated words
                return True
            return False
        
        si_repetitive = is_repetitive(text_si)
        en_repetitive = is_repetitive(text_en)
        
        # Decision logic
        if si_repetitive and not en_repetitive and words_en > 0:
            return text_en, "English", text_si, text_en
        elif en_repetitive and not si_repetitive and words_si > 0:
            return text_si, "Sinhala", text_si, text_en
        elif has_sinhala and words_si >= 2 and not si_repetitive:
            return text_si, "Sinhala", text_si, text_en
        elif words_en > words_si and not en_repetitive:
            return text_en, "English", text_si, text_en
        elif words_si > 0 and not si_repetitive:
            return text_si, "Sinhala", text_si, text_en
        elif words_en > 0 and not en_repetitive:
            return text_en, "English", text_si, text_en
        else:
            return text_si or text_en, "Unknown", text_si, text_en
    
    def preprocess_audio(self, audio_data):
        """Clean and normalize audio"""
        if len(audio_data) == 0:
            return None
            
        # Convert to float32 and normalize
        audio_data = audio_data.astype(np.float32)
        
        # Remove DC offset
        audio_data = audio_data - np.mean(audio_data)
        
        # Normalize
        max_val = np.max(np.abs(audio_data))
        if max_val > 0:
            audio_data = audio_data / max_val * 0.8  # Keep some headroom
            
        return audio_data
    
    def transcribe_fast(self, audio_data):
        """Fast transcription with both models"""
        processed_audio = self.preprocess_audio(audio_data)
        if processed_audio is None:
            return None
            
        duration = len(processed_audio) / SAMPLE_RATE
        print(f"🎯 Transcribing {duration:.1f}s...")
        
        text_si = ""
        text_en = ""
        
        # Transcribe with both models (parallel would be better but simpler sequential for now)
        try:
            start_time = time.time()
            result_si = self.pipe_si(
                processed_audio, 
                generate_kwargs={
                    "language": "sinhalese", 
                    "task": "transcribe",
                    "return_timestamps": False
                }
            )
            text_si = result_si["text"].strip()
            si_time = time.time() - start_time
            print(f"   SI: {si_time:.1f}s")
        except Exception as e:
            print(f"⚠️ Sinhala error: {e}")
        
        try:
            start_time = time.time()
            result_en = self.pipe_en(
                processed_audio, 
                generate_kwargs={
                    "language": "english", 
                    "task": "transcribe",
                    "return_timestamps": False
                }
            )
            text_en = result_en["text"].strip()
            en_time = time.time() - start_time
            print(f"   EN: {en_time:.1f}s")
        except Exception as e:
            print(f"⚠️ English error: {e}")
        
        return self.smart_fusion(text_si, text_en)
    
    def audio_callback(self, indata, frames, time, status):
        """Smart voice activity detection callback"""
        if not self.is_recording:
            return
            
        # Convert to mono
        if len(indata.shape) > 1:
            audio_chunk = np.mean(indata, axis=1)
        else:
            audio_chunk = indata.flatten()
            
        # Calculate audio level
        audio_level = np.sqrt(np.mean(audio_chunk**2))
        
        # Update background noise estimation
        if not self.is_speaking:
            self.background_noise_level = 0.95 * self.background_noise_level + 0.05 * audio_level
        
        # Dynamic threshold based on background noise
        dynamic_threshold = max(SILENCE_THRESHOLD, self.background_noise_level * 3)
        
        # Voice activity detection
        is_speech_chunk = audio_level > dynamic_threshold
        
        if is_speech_chunk:
            if not self.is_speaking:
                self.is_speaking = True
                self.speech_buffer.clear()
                print(f"\\n🎤 Speech detected! (Level: {audio_level:.4f}, Threshold: {dynamic_threshold:.4f})")
            
            self.speech_buffer.extend(audio_chunk)
            self.speech_chunks += 1
            self.silence_chunks = 0
        else:
            if self.is_speaking:
                self.speech_buffer.extend(audio_chunk)  # Keep some trailing audio
                self.silence_chunks += 1
            
        # Show live feedback
        if hasattr(self, 'feedback_counter'):
            self.feedback_counter += 1
        else:
            self.feedback_counter = 0
            
        if self.feedback_counter % 25 == 0:  # Every ~250ms
            if self.is_speaking:
                duration = len(self.speech_buffer) / SAMPLE_RATE
                bar_length = min(int(audio_level * 100), 30)
                bar = "█" * bar_length + "░" * (30 - bar_length)
                print(f"\\r🔴 [{bar}] {duration:.1f}s", end="", flush=True)
            
        # Process speech when conditions are met
        speech_duration = len(self.speech_buffer) / SAMPLE_RATE if self.speech_buffer else 0
        silence_duration = self.silence_chunks * CHUNK_SIZE / SAMPLE_RATE
        
        should_process = False
        
        if (self.is_speaking and 
            speech_duration >= MIN_SPEECH_DURATION and 
            silence_duration >= SILENCE_DURATION):
            should_process = True
            reason = f"Natural pause after {speech_duration:.1f}s"
            
        elif speech_duration >= MAX_SPEECH_DURATION:
            should_process = True
            reason = f"Max duration reached: {speech_duration:.1f}s"
            
        if should_process and len(self.speech_buffer) > 0:
            # Avoid processing too frequently
            current_time = time.time()
            if current_time - self.last_process_time > 2.0:  # At least 2 seconds between processing
                audio_data = np.array(self.speech_buffer.copy())
                self.speech_buffer.clear()
                self.is_speaking = False
                self.silence_chunks = 0
                self.speech_chunks = 0
                self.last_process_time = current_time
                
                print(f"\\n🎯 Processing: {reason}")
                self.audio_queue.put(audio_data)
    
    def run(self):
        """Main run loop with improved responsiveness"""
        print("⚡ Fast Responsive Speech-to-Text")
        print("=" * 50)
        
        if not self.load_models():
            print("❌ Failed to load models")
            return
        
        print("\\n🎤 Starting microphone...")
        print("💡 Speak clearly and pause briefly between phrases")
        print("⏱️ Processing will happen after natural pauses")
        print("🛑 Press Ctrl+C to stop\\n")
        
        self.is_recording = True
        
        # Start audio stream with smaller chunks for responsiveness
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            callback=self.audio_callback,
            blocksize=CHUNK_SIZE,
            dtype='float32'
        ):
            print("✅ 🎤 Ready! Start speaking...")
            
            try:
                while True:
                    if not self.audio_queue.empty():
                        audio_data = self.audio_queue.get()
                        
                        result = self.transcribe_fast(audio_data)
                        if result:
                            final_text, chosen, sinhala_text, english_text = result
                            
                            timestamp = time.strftime("%H:%M:%S")
                            print(f"\\n📝 [{timestamp}] ({chosen}): {final_text}")
                            
                            if len(sinhala_text) > 0 and len(english_text) > 0 and chosen != "None":
                                print(f"    🇱🇰 SI: {sinhala_text}")
                                print(f"    🇺🇸 EN: {english_text}")
                            
                            print("-" * 50)
                            print("🎤 Ready for next speech...")
                    
                    time.sleep(0.05)  # 50ms polling
                    
            except KeyboardInterrupt:
                print("\\n🛑 Stopping...")
                self.is_recording = False

if __name__ == "__main__":
    stt = FastRealTimeSTT()
    stt.run()