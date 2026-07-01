#!/usr/bin/env python3
"""
Fixed STT - No More Sinhala Garbage!
Quality-first transcription that chooses the best result
"""

import torch
import numpy as np
import sounddevice as sd
import time
from transformers import pipeline
import warnings
warnings.filterwarnings("ignore")

MODEL_NAME = "openai/whisper-small"
SAMPLE_RATE = 16000

class SmartSTT:
    def __init__(self):
        self.pipe = None
        
    def load_model(self):
        print("🚀 Loading Whisper model (this may take a moment)...")
        try:
            device = 0 if torch.cuda.is_available() else "cpu"
            torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            self.pipe = pipeline("automatic-speech-recognition", model=MODEL_NAME, torch_dtype=torch_dtype, device=device)
            print("✅ Ready to transcribe!")
            return True
        except Exception as e:
            print(f"❌ Error: {e}")
            return False
    
    def is_garbage(self, text):
        """Detect repetitive garbage (the main Sinhala problem)"""
        if not text or len(text.strip()) < 2:
            return True
            
        # Remove spaces and punctuation for analysis
        clean = text.replace(' ', '').replace('.', '').replace(',', '').replace('!', '').replace('?', '')
        if len(clean) < 3:
            return False
            
        # Check character repetition 
        char_counts = {}
        for char in clean:
            char_counts[char] = char_counts.get(char, 0) + 1
        
        if char_counts:
            max_count = max(char_counts.values())  
            repetition_ratio = max_count / len(clean)
            # If one character appears more than 40% of the time, it's garbage
            if repetition_ratio > 0.4:
                return True
        
        # Check word repetition
        words = text.split()
        if len(words) >= 3:
            unique_words = set(words)
            diversity = len(unique_words) / len(words)
            # If less than 50% unique words, probably garbage
            if diversity < 0.5:
                return True
                
        return False
    
    def has_sinhala(self, text):
        """Check if text contains Sinhala characters"""
        return any(0x0D80 <= ord(char) <= 0x0DFF for char in text)
    
    def score_quality(self, text):
        """Rate transcription quality 0-100"""
        if self.is_garbage(text):
            return 0  # Garbage gets zero points
            
        score = 50  # Base score
        words = text.split()
        
        # Length bonus (sweet spot is 2-8 words)
        if 2 <= len(words) <= 8:
            score += 30
        elif len(words) == 1 and 2 <= len(text) <= 15:
            score += 20  # Single word bonus
            
        # Diversity bonus
        if len(words) >= 2:
            unique_ratio = len(set(words)) / len(words)
            score += int(unique_ratio * 20)
            
        return min(score, 100)
    
    def transcribe_with_quality_check(self, audio):
        """Try multiple methods and pick the best quality result"""
        results = []
        
        # Method 1: Let Whisper auto-detect language
        try:
            result1 = self.pipe(audio, generate_kwargs={"task": "transcribe"})
            text1 = result1["text"].strip()
            score1 = self.score_quality(text1)
            is_sinhala1 = self.has_sinhala(text1)
            results.append((text1, "Auto-detect", score1, is_sinhala1))
        except Exception as e:
            print(f"Auto-detect failed: {e}")
        
        # Method 2: Force English transcription 
        try:
            result2 = self.pipe(audio, generate_kwargs={"language": "en", "task": "transcribe"})
            text2 = result2["text"].strip()
            score2 = self.score_quality(text2)
            results.append((text2, "English", score2, False))
        except Exception as e:
            print(f"English transcription failed: {e}")
        
        # Pick the best result
        if not results:
            return "No speech detected", "Failed"
            
        # Remove garbage results (score 0)
        good_results = [(text, method, score, is_si) for text, method, score, is_si in results if score > 0]
        
        if not good_results:
            # All results are garbage - return least bad one with warning
            if results:
                text, method, _, is_si = results[0]
                lang = "Sinhala 🇱🇰" if is_si else "English 🇺🇸"
                return text, f"{lang} (Low Quality)"
            return "No speech", "Failed"
        
        # Sort by quality score (highest first)
        good_results.sort(key=lambda x: x[2], reverse=True)
        
        # Return the best result
        text, method, score, is_sinhala = good_results[0]
        lang = "Sinhala 🇱🇰" if is_sinhala else "English 🇺🇸"
        quality = "Excellent" if score >= 80 else "Good" if score >= 60 else "Fair"
        
        return text, f"{lang} ({quality})"
    
    def record_audio(self, duration=3):
        """Record audio from microphone"""
        print(f"🔴 Recording {duration} seconds... speak now!")
        
        # Record
        audio = sd.rec(int(duration * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype='float32')
        sd.wait()  # Wait for recording to complete
        
        # Check audio level
        audio_flat = audio.flatten()
        level = np.max(np.abs(audio_flat))
        
        print(f"📊 Audio level: {level:.4f}")
        
        if level < 0.01:
            print("⚠️  Too quiet - try speaking louder!")
            return None
        
        # Normalize audio 
        if level > 0:
            audio_flat = audio_flat / level * 0.8
            
        return audio_flat
    
    def run_continuous(self):
        """Main loop - press Enter to record"""
        print("🎯 Smart STT - Fixed Sinhala Issues!")
        print("="*40)
        
        if not self.load_model():
            return
            
        print("\\n💡 How to use:")
        print("• Press ENTER to record 3 seconds") 
        print("• Speak in Sinhala or English")
        print("• Quality filtering prevents garbage!")
        print("• Type 'quit' to exit\\n")
        
        while True:
            try:
                user_input = input("🎤 Press ENTER to record (or 'quit'): ").strip()
                
                if user_input.lower() in ['quit', 'q', 'exit']:
                    break
                
                # Record audio
                audio = self.record_audio()
                if audio is None:
                    continue
                    
                print("🎯 Transcribing...")
                text, info = self.transcribe_with_quality_check(audio)
                
                # Display result  
                print("\\n" + "="*50)
                print(f"🎤 RESULT: {info}")
                print(f"💬 \"{text}\"")
                print("="*50 + "\\n")
                
            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"❌ Error: {e}")
        
        print("\\n👋 Goodbye!")

if __name__ == "__main__":
    stt = SmartSTT()
    stt.run_continuous()