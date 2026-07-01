#!/usr/bin/env python3
"""
Ultra-Fast Speech Detection - Immediate Response Version
Processes speech as soon as you stop talking
"""

import torch
import numpy as np
import sounddevice as sd
import time
from transformers import pipeline
import warnings
warnings.filterwarnings("ignore")

# Models
SINHALA_MODEL = "openai/whisper-small"
ENGLISH_MODEL = "openai/whisper-large-v3"

# Fast settings
SAMPLE_RATE = 16000
RECORD_SECONDS = 4  # Record in 4-second chunks
SILENCE_THRESHOLD = 0.003
MIN_SPEECH_LENGTH = 1.5  # Minimum 1.5 seconds

class UltraFastSTT:
    def __init__(self):
        self.pipe_si = None
        self.pipe_en = None
        
    def load_models(self):
        """Load models quickly"""
        print("🚀 Loading models...")
        device = 0 if torch.cuda.is_available() else "cpu"
        torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        
        try:
            self.pipe_si = pipeline("automatic-speech-recognition", model=SINHALA_MODEL, torch_dtype=torch_dtype, device=device)
            self.pipe_en = pipeline("automatic-speech-recognition", model=ENGLISH_MODEL, torch_dtype=torch_dtype, device=device)
            print("✅ Models loaded!")
            return True
        except Exception as e:
            print(f"❌ Error: {e}")
            return False
    
    def has_sinhala(self, text):
        """Quick Sinhala detection"""
        sinhala_chars = 'අආඇඈඉඊඋඌඑඒඔඕකගචජටඩතදනපබමයරලවසහළ'
        return any(c in sinhala_chars for c in text)
    
    def choose_best(self, si_text, en_text):
        """Quick language selection"""
        si_words = len(si_text.split()) if si_text else 0
        en_words = len(en_text.split()) if en_text else 0
        
        # Check for repetitive patterns
        def is_bad(text):
            if not text or len(text) < 5:
                return True
            words = text.split()
            return len(set(words)) < len(words) * 0.6  # Too repetitive
        
        si_bad = is_bad(si_text)
        en_bad = is_bad(en_text)
        
        # Decision logic
        if si_bad and not en_bad:
            return en_text, "English"
        elif en_bad and not si_bad:
            return si_text, "Sinhala"
        elif self.has_sinhala(si_text) and si_words >= 2:
            return si_text, "Sinhala"
        elif en_words > si_words:
            return en_text, "English"
        else:
            return si_text or en_text, "Auto"
    
    def record_and_transcribe(self):
        """Record audio and transcribe immediately"""
        print(f"\\n🔴 Recording for {RECORD_SECONDS} seconds...")
        print("   Speak now!")
        
        # Record audio
        audio = sd.rec(int(RECORD_SECONDS * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype='float32')
        sd.wait()
        
        # Check audio level
        audio_flat = audio.flatten()
        max_level = np.max(np.abs(audio_flat))
        
        if max_level < 0.01:
            print("⚠️ Very low audio - try speaking louder")
            return
        
        # Quick silence trimming
        # Find first and last points above threshold
        levels = np.abs(audio_flat)
        speech_mask = levels > SILENCE_THRESHOLD
        
        if not np.any(speech_mask):
            print("❌ No speech detected")
            return
            
        first_speech = np.where(speech_mask)[0][0]
        last_speech = np.where(speech_mask)[0][-1]
        
        # Add small buffers
        start_idx = max(0, first_speech - int(0.2 * SAMPLE_RATE))
        end_idx = min(len(audio_flat), last_speech + int(0.2 * SAMPLE_RATE))
        
        trimmed_audio = audio_flat[start_idx:end_idx]
        speech_duration = len(trimmed_audio) / SAMPLE_RATE
        
        if speech_duration < MIN_SPEECH_LENGTH:
            print(f"⚠️ Speech too short ({speech_duration:.1f}s) - try speaking more")
            return
        
        print(f"🎯 Processing {speech_duration:.1f}s of speech...")
        
        # Normalize
        if np.max(np.abs(trimmed_audio)) > 0:
            trimmed_audio = trimmed_audio / np.max(np.abs(trimmed_audio)) * 0.8
        
        # Transcribe with both models
        si_text = ""
        en_text = ""
        
        try:
            print("   🇱🇰 Sinhala...")
            result = self.pipe_si(trimmed_audio, generate_kwargs={"language": "sinhalese", "task": "transcribe"})
            si_text = result["text"].strip()
        except Exception as e:
            print(f"   ⚠️ Sinhala error: {e}")
        
        try:
            print("   🇺🇸 English...")
            result = self.pipe_en(trimmed_audio, generate_kwargs={"language": "english", "task": "transcribe"})
            en_text = result["text"].strip()
        except Exception as e:
            print(f"   ⚠️ English error: {e}")
        
        # Choose best result
        final_text, language = self.choose_best(si_text, en_text)
        
        # Display results
        print("\\n" + "="*60)
        print(f"📝 RESULT ({language}): {final_text}")
        if si_text and en_text and si_text != en_text:
            print(f"\\n🇱🇰 Sinhala: {si_text}")
            print(f"🇺🇸 English: {en_text}")
        print("="*60)
    
    def run(self):
        """Main loop"""
        print("⚡ Ultra-Fast Speech Recognition")
        print("="*50)
        
        if not self.load_models():
            return
        
        print("\\n💡 Instructions:")
        print("• Press ENTER to start recording")
        print("• Speak clearly for 2-4 seconds")
        print("• Results appear immediately after recording")
        print("• Type 'quit' to exit")
        
        while True:
            try:
                user_input = input("\\n⏸️ Press ENTER to record (or 'quit'): ").strip().lower()
                
                if user_input in ['quit', 'exit', 'q']:
                    break
                
                self.record_and_transcribe()
                
            except KeyboardInterrupt:
                break
        
        print("\\n👋 Goodbye!")

if __name__ == "__main__":
    stt = UltraFastSTT()
    stt.run()