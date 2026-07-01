#!/usr/bin/env python3
"""
Improved Sinhala-English STT with Better Language Detection
Optimized specifically for accurate Sinhala transcription
"""

import torch
import numpy as np
import sounddevice as sd
import time
from transformers import pipeline
import warnings
warnings.filterwarnings("ignore")

# Use small model which often works better for Sinhala
MODEL_NAME = "openai/whisper-small"

# Optimized settings
SAMPLE_RATE = 16000
RECORD_SECONDS = 4  # Slightly longer for better accuracy
SILENCE_THRESHOLD = 0.003

class ImprovedSinhalaSTT:
    def __init__(self):
        self.pipe = None
        
    def load_model(self):
        """Load Whisper model with optimizations"""
        print("🚀 Loading optimized Whisper model...")
        
        try:
            device = 0 if torch.cuda.is_available() else "cpu"
            torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            
            self.pipe = pipeline(
                "automatic-speech-recognition", 
                model=MODEL_NAME,
                torch_dtype=torch_dtype,
                device=device
            )
            print("✅ Model loaded successfully!")
            return True
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            return False
    
    def is_sinhala(self, text):
        """Advanced Sinhala detection"""
        if not text or len(text.strip()) < 2:
            return False
            
        # Comprehensive Sinhala Unicode ranges
        sinhala_ranges = [
            (0x0D82, 0x0D83),  # Sinhala signs
            (0x0D85, 0x0D96),  # Sinhala vowels
            (0x0D9A, 0x0DB1),  # Sinhala consonants
            (0x0DB3, 0x0DBB),  # Sinhala consonants
            (0x0DBD, 0x0DBD),  # Sinhala consonants
            (0x0DC0, 0x0DC6),  # Sinhala consonants
            (0x0DCA, 0x0DCA),  # Sinhala virama
            (0x0DCF, 0x0DD4),  # Sinhala vowel signs
            (0x0DD6, 0x0DD6),  # Sinhala vowel signs
            (0x0DD8, 0x0DDF),  # Sinhala vowel signs
            (0x0DF2, 0x0DF3),  # Sinhala punctuation
        ]
        
        sinhala_count = 0
        total_chars = 0
        
        for char in text:
            if not char.isspace():
                total_chars += 1
                char_code = ord(char)
                for start, end in sinhala_ranges:
                    if start <= char_code <= end:
                        sinhala_count += 1
                        break
        
        if total_chars == 0:
            return False
            
        ratio = sinhala_count / total_chars
        return ratio > 0.15  # At least 15% Sinhala characters
    
    def clean_transcription(self, text):
        """Clean up transcription artifacts"""
        if not text:
            return ""
            
        # Remove excessive repetition
        words = text.split()
        if len(words) <= 1:
            return text
            
        # Check for repetitive patterns
        cleaned_words = []
        prev_word = ""
        repeat_count = 0
        
        for word in words:
            if word == prev_word:
                repeat_count += 1
                if repeat_count < 2:  # Allow max 2 repetitions
                    cleaned_words.append(word)
            else:
                cleaned_words.append(word)
                repeat_count = 0
            prev_word = word
        
        return " ".join(cleaned_words)
    
    def quality_score(self, text):
        """Calculate transcription quality score"""
        if not text or len(text.strip()) < 2:
            return 0
            
        words = text.split()
        if len(words) == 0:
            return 0
            
        # Factors for quality scoring
        length_score = min(len(words) / 5, 1)  # Prefer 3-5 words
        
        # Repetition penalty
        unique_words = set(words)
        diversity_score = len(unique_words) / len(words) if words else 0
        
        # Character repetition penalty
        chars = text.replace(' ', '')
        if len(chars) > 10:
            unique_chars = set(chars)
            char_diversity = len(unique_chars) / len(chars)
        else:
            char_diversity = 1.0
            
        # Combined score
        total_score = length_score * 0.3 + diversity_score * 0.5 + char_diversity * 0.2
        return total_score
    
    def transcribe_multiple_ways(self, audio_data):
        """Try multiple transcription approaches"""
        results = []
        
        # Method 1: Auto-detection (often best for mixed content)
        try:
            print("   🎯 Auto-detection...")
            result = self.pipe(audio_data, generate_kwargs={"task": "transcribe"})
            text = self.clean_transcription(result["text"].strip())
            if text:
                score = self.quality_score(text)
                results.append((text, "Auto", score, self.is_sinhala(text)))
                print(f"      → {text[:60]}{'...' if len(text) > 60 else ''}")
        except Exception as e:
            print(f"   ❌ Auto-detection failed: {e}")
        
        # Method 2: Force English
        try:
            print("   🇺🇸 English mode...")
            result = self.pipe(audio_data, generate_kwargs={"language": "en", "task": "transcribe"})
            text = self.clean_transcription(result["text"].strip())
            if text:
                score = self.quality_score(text)
                results.append((text, "English", score, False))
                print(f"      → {text[:60]}{'...' if len(text) > 60 else ''}")
        except Exception as e:
            print(f"   ❌ English mode failed: {e}")
        
        # Method 3: Try Sinhala (si)
        try:
            print("   🇱🇰 Sinhala mode (si)...")
            result = self.pipe(audio_data, generate_kwargs={"language": "si", "task": "transcribe"})
            text = self.clean_transcription(result["text"].strip())
            if text:
                score = self.quality_score(text)
                results.append((text, "Sinhala", score, True))
                print(f"      → {text[:60]}{'...' if len(text) > 60 else ''}")
        except Exception as e:
            print(f"   ❌ Sinhala (si) failed: {e}")
        
        return results
    
    def choose_best_transcription(self, results):
        """Choose the best transcription from multiple attempts"""
        if not results:
            return "No speech detected", "Unknown"
        
        # Filter out very low quality results
        good_results = [(text, method, score, is_si) for text, method, score, is_si in results if score > 0.2]
        
        if not good_results:
            # If no good results, return the best available
            best = max(results, key=lambda x: x[2])  # Best score
            return best[0], f"{best[1]} (Low Confidence)"
        
        # Prioritize by content type and quality
        sinhala_results = [(text, method, score) for text, method, score, is_si in good_results if is_si]
        english_results = [(text, method, score) for text, method, score, is_si in good_results if not is_si]
        
        # If we have clear Sinhala content, prefer it
        if sinhala_results:
            best_sinhala = max(sinhala_results, key=lambda x: x[2])
            return best_sinhala[0], f"Sinhala 🇱🇰 ({best_sinhala[1]})"
        
        # Otherwise, prefer English results
        if english_results:
            best_english = max(english_results, key=lambda x: x[2])
            return best_english[0], f"English 🇺🇸 ({best_english[1]})"
        
        # Fallback to best overall score
        best = max(good_results, key=lambda x: x[2])
        lang = "Sinhala 🇱🇰" if best[3] else "English 🇺🇸"
        return best[0], f"{lang} ({best[1]})"
    
    def record_and_process(self):
        """Record and process with improved methods"""
        print(f"\\n🔴 Recording {RECORD_SECONDS} seconds...")
        print("   Speak clearly in Sinhala or English!")
        
        # Record with countdown
        for i in range(3, 0, -1):
            print(f"   {i}...", end="", flush=True)
            time.sleep(0.5)
        print(" 🎤 GO!")
        
        # Record audio
        audio = sd.rec(
            int(RECORD_SECONDS * SAMPLE_RATE), 
            samplerate=SAMPLE_RATE, 
            channels=1, 
            dtype='float32'
        )
        sd.wait()
        
        audio_flat = audio.flatten()
        max_level = np.max(np.abs(audio_flat))
        
        print(f"\\n📊 Audio captured - Level: {max_level:.4f}")
        
        if max_level < 0.005:
            print("⚠️ Audio too quiet - please speak louder!")
            return
        
        # Smart trimming
        mask = np.abs(audio_flat) > SILENCE_THRESHOLD
        if np.any(mask):
            indices = np.where(mask)[0]
            start = max(0, indices[0] - int(0.2 * SAMPLE_RATE))
            end = min(len(audio_flat), indices[-1] + int(0.3 * SAMPLE_RATE))
            
            trimmed = audio_flat[start:end]
            duration = len(trimmed) / SAMPLE_RATE
            
            if duration < 0.8:
                print("⚠️ Speech too short - please speak for longer!")
                return
                
            print(f"🎯 Processing {duration:.1f}s of speech...")
            
            # Normalize audio
            if np.max(np.abs(trimmed)) > 0:
                trimmed = trimmed / np.max(np.abs(trimmed)) * 0.9
            
            # Try multiple transcription methods
            results = self.transcribe_multiple_ways(trimmed)
            
            # Choose best result
            if results:
                text, method = self.choose_best_transcription(results)
                
                # Display result with confidence
                print("\\n" + "="*70)
                print(f"📝 FINAL RESULT ({method})")
                print(f"💬 \"{text}\"")
                
                # Show all attempts if multiple
                if len(results) > 1:
                    print(f"\\n📊 All attempts:")
                    for i, (t, m, s, is_si) in enumerate(results, 1):
                        lang_emoji = "🇱🇰" if is_si else "🇺🇸"
                        print(f"   {i}. {lang_emoji} {m}: \"{t}\" (Score: {s:.2f})")
                        
                print("="*70)
            else:
                print("❌ No transcription results - please try again")
        else:
            print("❌ No speech detected - please check your microphone")
    
    def run(self):
        """Main interactive loop"""
        print("⚡ Improved Sinhala-English STT")
        print("="*50)
        
        if not self.load_model():
            return
        
        print("\\n💡 Instructions:")
        print("• Press ENTER to record for 4 seconds")  
        print("• Speak clearly - Sinhala or English")
        print("• Multiple detection methods for best accuracy")
        print("• Type 'quit' to exit\\n")
        
        while True:
            try:
                cmd = input("🎤 Press ENTER to record (or 'quit'): ").strip().lower()
                
                if cmd in ['quit', 'exit', 'q']:
                    print("👋 Goodbye!")
                    break
                
                self.record_and_process()
                
            except KeyboardInterrupt:
                print("\\n👋 Goodbye!")
                break

if __name__ == "__main__":
    stt = ImprovedSinhalaSTT()
    stt.run()