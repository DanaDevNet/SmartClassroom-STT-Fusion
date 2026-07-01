#!/usr/bin/env python3
"""
Single Model Fast STT - For quick testing
Uses only one Whisper model to avoid loading issues
"""

import torch
import numpy as np
import sounddevice as sd
import time
from transformers import pipeline
import warnings
warnings.filterwarnings("ignore")

# Use only small model for speed
MODEL_NAME = "openai/whisper-small"

# Fast settings  
SAMPLE_RATE = 16000
RECORD_SECONDS = 3  # Quick 3-second recordings
SILENCE_THRESHOLD = 0.003

class SingleModelSTT:
    def __init__(self):
        self.pipe = None
        
    def load_model(self):
        """Load single Whisper model"""
        print("🚀 Loading Whisper model...")
        
        try:
            device = 0 if torch.cuda.is_available() else "cpu"
            torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            
            self.pipe = pipeline(
                "automatic-speech-recognition", 
                model=MODEL_NAME,
                torch_dtype=torch_dtype,
                device=device
            )
            print("✅ Model loaded!")
            return True
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            return False
    
    def detect_sinhala(self, text):
        """Advanced Sinhala detection"""
        if not text or len(text) < 2:
            return False
            
        # Extended Sinhala character set
        sinhala_chars = set([
            # Vowels
            'අ', 'ආ', 'ඇ', 'ඈ', 'ඉ', 'ඊ', 'උ', 'ඌ', 'ඍ', 'ඎ', 'ඏ', 'ඐ', 'එ', 'ඒ', 'ඓ', 'ඔ', 'ඕ', 'ඖ',
            # Consonants  
            'ක', 'ග', 'ඟ', 'ච', 'ජ', 'ඤ', 'ට', 'ඩ', 'ණ', 'ත', 'ද', 'ධ', 'න', 'ප', 'බ', 'භ', 'ම', 
            'ය', 'ර', 'ල', 'ව', 'ශ', 'ෂ', 'ස', 'හ', 'ළ', 'ෆ',
            # Diacritics
            '්', 'ා', 'ි', 'ී', 'ු', 'ූ', 'ෘ', 'ෙ', 'ේ', 'ො', 'ෝ', 'ෞ', 'ං', 'ඃ', 'ෲ'
        ])
        
        sinhala_count = sum(1 for char in text if char in sinhala_chars)
        total_chars = len([c for c in text if not c.isspace()])
        
        if total_chars == 0:
            return False
            
        sinhala_ratio = sinhala_count / total_chars
        return sinhala_ratio > 0.2  # At least 20% Sinhala characters
    
    def is_good_quality(self, text):
        """Check if transcription is good quality"""
        if not text or len(text.strip()) < 3:
            return False
            
        text = text.strip()
        
        # Check for excessive character repetition (major issue with Sinhala)
        if len(text) > 10:
            # Count repeated characters
            char_counts = {}
            for char in text.replace(' ', ''):
                char_counts[char] = char_counts.get(char, 0) + 1
            
            # If any single character appears more than 40% of the time, it's garbage
            total_chars = len(text.replace(' ', ''))
            for count in char_counts.values():
                if count / total_chars > 0.4:
                    return False
        
        # Check for word repetition
        words = text.split()
        if len(words) >= 3:
            unique_words = set(words)
            word_diversity = len(unique_words) / len(words)
            
            # If less than 50% unique words, likely repetitive garbage
            if word_diversity < 0.5:
                return False
        
        # Check for meaningful content length
        if len(words) == 1 and len(text) > 50:  # Single very long "word"
            return False
            
        return True
    
    def choose_best_result(self, results):
        """Choose best transcription result with improved logic"""
        if not results:
            return "No speech detected", "Unknown"
        
        print("\n🔍 Analyzing results...")
        
        # Analyze each result
        scored_results = []
        for name, text in results.items():
            if not text.strip():
                continue
                
            is_good = self.is_good_quality(text)
            is_sinhala = self.detect_sinhala(text)
            word_count = len(text.split())
            
            print(f"   {name}: Quality={is_good}, Sinhala={is_sinhala}, Words={word_count}")
            
            # Calculate comprehensive score
            score = 0
            
            # Base quality score
            if is_good:
                score += 100
            else:
                score += 10  # Very low score for poor quality
            
            # Word count bonus
            score += min(word_count * 5, 25)  # Max 25 points for word count
            
            # Language consistency bonus
            if is_sinhala and "Sinhala" in name:
                score += 20
            elif not is_sinhala and "English" in name:
                score += 20
            elif "Auto" in name:
                score += 15  # Neutral bonus for auto-detect
            
            scored_results.append((text, name, score, is_good, is_sinhala))
        
        if not scored_results:
            return "No valid transcription", "Unknown"
        
        # Sort by score (highest first)
        scored_results.sort(key=lambda x: x[2], reverse=True)
        
        # Show scoring for debugging
        print("\n📊 Scoring results:")
        for text, name, score, is_good, is_sinhala in scored_results:
            quality_icon = "✅" if is_good else "❌"
            lang_icon = "🇱🇰" if is_sinhala else "🇺🇸"
            print(f"   {quality_icon} {lang_icon} {name}: {score} points")
        
        # Choose the best result
        best_text, best_name, best_score, is_good, is_sinhala = scored_results[0]
        
        # Determine language label
        if is_sinhala:
            language = "Sinhala 🇱🇰"
        else:
            language = "English 🇺🇸"
        
        confidence = "High" if is_good and best_score > 100 else "Medium" if best_score > 50 else "Low"
        
        return best_text, f"{language} ({best_name}, {confidence} Confidence)"
    
    def transcribe_audio(self, audio_data, language_hint=None):
        """Transcribe with improved language detection"""
        # Clean audio
        audio_data = audio_data.astype(np.float32)
        if np.max(np.abs(audio_data)) > 0:
            audio_data = audio_data / np.max(np.abs(audio_data)) * 0.8
        
        results = {}
        
        # Try different approaches for better Sinhala support
        transcription_configs = [
            ("Auto-detect", None, {}),
            ("Sinhala (si)", "si", {}),
            ("English", "en", {}),
            ("Sinhala (auto)", None, {"task": "transcribe"})
        ]
        
        for name, lang_code, extra_kwargs in transcription_configs:
            try:
                print(f"   🔍 Trying {name}...")
                
                generate_kwargs = {"task": "transcribe"}
                if lang_code:
                    generate_kwargs["language"] = lang_code
                generate_kwargs.update(extra_kwargs)
                
                result = self.pipe(audio_data, generate_kwargs=generate_kwargs)
                text = result["text"].strip()
                
                # Skip empty or very short results
                if len(text) < 2:
                    print(f"      → (too short)")
                    continue
                    
                # Check for repetitive garbage (common Sinhala issue)
                words = text.split()
                if len(words) > 3:
                    unique_words = set(words)
                    repetition_ratio = len(unique_words) / len(words)
                    if repetition_ratio < 0.3:  # More than 70% repeated words
                        print(f"      → (repetitive, skipping)")
                        continue
                
                results[name] = text
                print(f"      → {text[:50]}{'...' if len(text) > 50 else ''}")
                
            except Exception as e:
                print(f"   ❌ {name} error: {str(e)[:50]}...")
                continue
        
        # Choose best result with improved logic
        return self.choose_best_result(results)
    
    def record_and_process(self):
        """Record and immediately process"""
        print(f"\\n🔴 Recording {RECORD_SECONDS} seconds...")
        print("   Speak now!")
        
        # Record
        audio = sd.rec(
            int(RECORD_SECONDS * SAMPLE_RATE), 
            samplerate=SAMPLE_RATE, 
            channels=1, 
            dtype='float32'
        )
        sd.wait()
        
        audio_flat = audio.flatten()
        max_level = np.max(np.abs(audio_flat))
        
        print(f"📊 Audio level: {max_level:.4f}")
        
        if max_level < 0.005:
            print("⚠️ Very quiet - try speaking louder!")
            return
        
        # Simple trimming - remove very quiet parts
        mask = np.abs(audio_flat) > SILENCE_THRESHOLD
        if np.any(mask):
            first = np.where(mask)[0][0]
            last = np.where(mask)[0][-1]
            
            # Add small buffer
            start = max(0, first - int(0.1 * SAMPLE_RATE))
            end = min(len(audio_flat), last + int(0.1 * SAMPLE_RATE))
            
            trimmed = audio_flat[start:end]
            duration = len(trimmed) / SAMPLE_RATE
            
            if duration < 0.5:
                print("⚠️ Speech too short - try speaking longer")
                return
                
            print(f"🎯 Processing {duration:.1f}s of speech...")
            
            # Transcribe
            text, language = self.transcribe_audio(trimmed)
            
            # Display result
            print("\\n" + "="*60)
            print(f"📝 RESULT ({language})")
            print(f"💬 \"{text}\"")
            print("="*60)
        else:
            print("❌ No speech detected - try speaking louder")
    
    def run(self):
        """Main interactive loop"""
        print("⚡ Single Model Fast STT")
        print("="*40)
        
        if not self.load_model():
            return
        
        print("\\n💡 How to use:")
        print("• Press ENTER to start 3-second recording")
        print("• Speak clearly in Sinhala or English")
        print("• Results appear immediately")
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
    stt = SingleModelSTT()
    stt.run()