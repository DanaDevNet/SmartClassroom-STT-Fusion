#!/usr/bin/env python3
"""
Auto Demo - Shows how quality filtering fixes Sinhala issues
"""

import torch
import numpy as np
import sounddevice as sd
import time
from transformers import pipeline
import random
import warnings
warnings.filterwarnings("ignore")

MODEL_NAME = "openai/whisper-small"
SAMPLE_RATE = 16000

class STTDemo:
    def __init__(self):
        self.pipe = None
        
    def load_model(self):
        print("🚀 Loading Whisper model...")
        try:
            device = 0 if torch.cuda.is_available() else "cpu"
            torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            self.pipe = pipeline("automatic-speech-recognition", model=MODEL_NAME, torch_dtype=torch_dtype, device=device)
            print("✅ Model loaded successfully!")
            return True
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            return False
    
    def is_garbage(self, text):
        """Detect repetitive garbage"""
        if not text or len(text.strip()) < 2:
            return True
            
        clean_text = text.replace(' ', '').replace('.', '').replace(',', '')
        if len(clean_text) < 3:
            return False
            
        # Character repetition check
        char_counts = {}
        for char in clean_text:
            char_counts[char] = char_counts.get(char, 0) + 1
        
        if char_counts:
            max_count = max(char_counts.values())
            repetition_ratio = max_count / len(clean_text)
            if repetition_ratio > 0.4:  # More than 40% repetition
                print(f"      ⚠️  Detected {repetition_ratio:.1%} character repetition")
                return True
        
        # Word repetition check  
        words = text.split()
        if len(words) >= 3:
            unique_words = set(words)
            word_diversity = len(unique_words) / len(words)
            if word_diversity < 0.5:
                print(f"      ⚠️  Low word diversity: {word_diversity:.1%}")
                return True
                
        return False
    
    def has_sinhala(self, text):
        """Check for Sinhala characters"""
        return any(0x0D80 <= ord(char) <= 0x0DFF for char in text)
    
    def score_quality(self, text):
        """Rate transcription quality 0-100"""
        if self.is_garbage(text):
            return 0
            
        score = 40
        words = text.split()
        
        # Length scoring
        if 1 <= len(words) <= 8:
            score += 30
        elif 9 <= len(words) <= 15:
            score += 20
            
        # Diversity bonus
        if len(words) >= 2:
            unique_ratio = len(set(words)) / len(words)
            score += int(unique_ratio * 30)
            
        return min(score, 100)
    
    def test_transcription(self, audio_data):
        """Test with quality filtering"""
        print("\\n🎯 Testing transcription methods...")
        results = []
        
        # Test 1: Auto-detect 
        print("   1️⃣ Auto-detect language...")
        try:
            result = self.pipe(audio_data, generate_kwargs={"task": "transcribe"})
            text = result["text"].strip()
            score = self.score_quality(text)
            is_sinhala = self.has_sinhala(text)
            results.append((text, "Auto", score, is_sinhala))
            
            lang_flag = "🇱🇰" if is_sinhala else "🇺🇸"
            print(f"      {lang_flag} Result: \"{text[:50]}{'...' if len(text) > 50 else ''}\"")
            print(f"      Quality Score: {score}/100")
        except Exception as e:
            print(f"      ❌ Failed: {e}")
        
        # Test 2: Force English
        print("\\n   2️⃣ Force English...")  
        try:
            result = self.pipe(audio_data, generate_kwargs={"language": "en", "task": "transcribe"})
            text = result["text"].strip()
            score = self.score_quality(text)
            results.append((text, "English", score, False))
            
            print(f"      🇺🇸 Result: \"{text[:50]}{'...' if len(text) > 50 else ''}\"")
            print(f"      Quality Score: {score}/100")
        except Exception as e:
            print(f"      ❌ Failed: {e}")
        
        # Choose best result
        print("\\n📊 Quality Analysis:")
        if not results:
            print("   ❌ No results to compare")
            return
            
        # Filter out garbage (score 0)
        good_results = [(text, method, score, is_si) for text, method, score, is_si in results if score > 0]
        
        if not good_results:
            print("   ⚠️ All results are garbage quality")
            for text, method, score, is_si in results:
                lang = "Sinhala 🇱🇰" if is_si else "English 🇺🇸" 
                print(f"   {method} ({lang}): {score}/100 - REJECTED")
            return
        
        # Sort by quality
        good_results.sort(key=lambda x: x[2], reverse=True)
        
        print("   Results ranked by quality:")
        for i, (text, method, score, is_si) in enumerate(good_results):
            lang = "Sinhala 🇱🇰" if is_si else "English 🇺🇸"
            status = "✅ SELECTED" if i == 0 else "⏸️ Backup"
            print(f"   #{i+1}. {method} ({lang}): {score}/100 {status}")
        
        # Show final choice
        best_text, best_method, best_score, best_is_si = good_results[0]
        best_lang = "Sinhala 🇱🇰" if best_is_si else "English 🇺🇸"
        
        print("\\n" + "="*60)
        print(f"🏆 FINAL RESULT ({best_method} - {best_lang}, Score: {best_score}/100)")
        print(f"💬 \"{best_text}\"")
        print("="*60)
    
    def record_audio(self, duration=3):
        """Record audio from microphone"""
        print(f"\\n🔴 Recording {duration} seconds... Speak now!")
        audio = sd.rec(int(duration * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype='float32')
        sd.wait()
        
        audio_flat = audio.flatten()
        level = np.max(np.abs(audio_flat))
        
        print(f"📊 Audio captured - Level: {level:.4f}")
        
        if level < 0.005:
            print("⚠️ Audio too quiet - try speaking louder!")
            return None
        
        # Normalize 
        if level > 0:
            audio_flat = audio_flat / level * 0.7
            
        return audio_flat
    
    def run_demo(self):
        print("🎯 STT Quality Demo - Fixes Sinhala Repetition Issues")
        print("="*62)
        
        if not self.load_model():
            return
            
        print("\\n💡 This demo shows how quality filtering prevents garbage results")
        print("📝 The system will test both auto-detect and English modes")  
        print("🏆 Then select the highest quality transcription") 
        
        for i in range(3):
            print(f"\\n🎬 Test #{i+1}")
            print("-" * 20)
            
            audio = self.record_audio()
            if audio is not None:
                self.test_transcription(audio)
            else:
                print("❌ Skipping due to low audio")
                
            if i < 2:
                print("\\n⏳ 2 seconds until next test...")
                time.sleep(2)
        
        print("\\n🎉 Demo complete! The quality filtering system prevents garbage Sinhala repetitions.")
        print("💡 Now it chooses the best transcription instead of forcing language detection.")

if __name__ == "__main__":
    demo = STTDemo()
    demo.run_demo()