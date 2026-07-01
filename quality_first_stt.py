#!/usr/bin/env python3
"""
Quality-First STT - Fixes Sinhala repetition garbage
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
RECORD_SECONDS = 3

class QualityFirstSTT:
    def __init__(self):
        self.pipe = None
        
    def load_model(self):
        print("🚀 Loading model...")
        try:
            device = 0 if torch.cuda.is_available() else "cpu"
            torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            self.pipe = pipeline("automatic-speech-recognition", model=MODEL_NAME, torch_dtype=torch_dtype, device=device)
            print("✅ Ready!")
            return True
        except Exception as e:
            print(f"❌ Error: {e}")
            return False
    
    def is_garbage(self, text):
        """Detect repetitive garbage (main Sinhala issue)"""
        if not text or len(text.strip()) < 3:
            return True
            
        # Check for excessive character repetition
        clean_text = text.replace(' ', '')
        if len(clean_text) > 10:
            char_counts = {}
            for char in clean_text:
                char_counts[char] = char_counts.get(char, 0) + 1
            
            # If any character appears more than 40% of the time, it's garbage
            max_count = max(char_counts.values()) if char_counts else 0
            if max_count / len(clean_text) > 0.4:
                return True
        
        # Check for word repetition
        words = text.split()
        if len(words) >= 3:
            unique_words = set(words)
            if len(unique_words) / len(words) < 0.5:  # Less than 50% unique words
                return True
                
        return False
    
    def has_sinhala(self, text):
        """Check for Sinhala characters"""
        if not text:
            return False
        # Sinhala Unicode range
        return any(0x0D80 <= ord(char) <= 0x0DFF for char in text)
    
    def score_quality(self, text):
        """Score transcription quality 0-100"""
        if self.is_garbage(text):
            return 0  # Garbage gets zero
            
        score = 50  # Base score
        words = text.split()
        
        # Length bonus
        if 2 <= len(words) <= 6:
            score += 30
        elif len(words) == 1 and 3 <= len(text) <= 20:
            score += 20
            
        # Diversity bonus
        if len(words) >= 2:
            unique = len(set(words))
            score += int((unique / len(words)) * 20)
            
        return min(score, 100)
    
    def transcribe_both(self, audio):
        """Try both English and auto-detect"""
        results = []
        
        # Method 1: Auto-detect
        try:
            print("   🎯 Auto-detect...")
            result = self.pipe(audio, generate_kwargs={"task": "transcribe"})
            text = result["text"].strip()
            score = self.score_quality(text)
            has_sinhala = self.has_sinhala(text)
            results.append((text, "Auto", score, has_sinhala))
            print(f"      Score: {score} - {text[:40]}{'...' if len(text) > 40 else ''}")
        except Exception as e:
            print(f"   ❌ Auto failed: {e}")
        
        # Method 2: Force English
        try:
            print("   🇺🇸 English...")
            result = self.pipe(audio, generate_kwargs={"language": "en", "task": "transcribe"})
            text = result["text"].strip()
            score = self.score_quality(text)
            results.append((text, "English", score, False))
            print(f"      Score: {score} - {text[:40]}{'...' if len(text) > 40 else ''}")
        except Exception as e:
            print(f"   ❌ English failed: {e}")
            
        return results
    
    def choose_best(self, results):
        """Pick the highest quality result"""
        if not results:
            return "No speech detected", "Unknown"
            
        # Remove garbage (score 0)
        good_results = [(text, method, score, has_si) for text, method, score, has_si in results if score > 0]
        
        if not good_results:
            # All garbage - return something
            if results:
                text, method, _, __ = results[0] 
                return text, f"{method} (Poor Quality)"
            return "No speech", "Unknown"
        
        # Sort by score (best first)
        good_results.sort(key=lambda x: x[2], reverse=True)
        
        print(f"\\n📊 Best result:")
        for text, method, score, has_si in good_results[:2]:  # Show top 2
            lang = "🇱🇰" if has_si else "🇺🇸"
            print(f"   {lang} {method}: {score}/100")
        
        # Choose highest scoring
        text, method, score, has_si = good_results[0]
        lang = "Sinhala 🇱🇰" if has_si else "English 🇺🇸"
        quality = "Good" if score >= 70 else "OK" if score >= 40 else "Fair"
        
        return text, f"{lang} ({method}, {quality})"
    
    def record_and_test(self):
        print(f"\\n🔴 Recording {RECORD_SECONDS} seconds - speak now!")
        
        audio = sd.rec(int(RECORD_SECONDS * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype='float32')
        sd.wait()
        
        audio_flat = audio.flatten()
        level = np.max(np.abs(audio_flat))
        print(f"📊 Audio level: {level:.4f}")
        
        if level < 0.01:
            print("⚠️ Too quiet!")
            return
        
        # Normalize
        if level > 0:
            audio_flat = audio_flat / level * 0.8
            
        print("🎯 Transcribing...")
        results = self.transcribe_both(audio_flat)
        
        if results:
            text, info = self.choose_best(results)
            print("\\n" + "="*60)
            print(f"🎤 RESULT ({info})")
            print(f'💬 "{text}"')
            print("="*60)
        else:
            print("❌ No results")
    
    def run(self):
        print("🎯 Quality-First STT - Fixes Sinhala Issues")
        print("="*50)
        
        if not self.load_model():
            return
            
        print("\\n💡 Instructions:")
        print("• Press ENTER to record 3 seconds")
        print("• Quality filtering prevents garbage results")
        print("• Type 'quit' to exit\\n")
        
        while True:
            try:
                cmd = input("🎤 Press ENTER (or 'quit'): ").strip()
                if cmd.lower() in ['quit', 'q', 'exit']:
                    break
                self.record_and_test()
            except KeyboardInterrupt:
                break
        
        print("👋 Goodbye!")

if __name__ == "__main__":
    stt = QualityFirstSTT()
    stt.run()