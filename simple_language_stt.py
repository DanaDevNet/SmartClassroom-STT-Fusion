#!/usr/bin/env python3
"""
Simple Language STT - Correct Language Detection
Sinhala input → Sinhala output | English input → English output
"""

import torch
import numpy as np
import sounddevice as sd
import os
from transformers import (
    WhisperForConditionalGeneration,
    WhisperProcessor
)
import warnings
warnings.filterwarnings("ignore")

class SimpleLanguageSTT:
    def __init__(self):
        self.sample_rate = 16000
        self.sinhala_model_path = "/Users/dananjayaariyasena/Desktop/SInhala STT checkpoint-500"
        
        self.sinhala_model = None
        self.sinhala_processor = None
        self.english_model = None
        self.english_processor = None
        self.sinhala_ready = False
        self.english_ready = False
        
    def load_models(self):
        """Load both language models"""
        print("🚀 Loading Simple Language STT...")
        
        # Load Sinhala model
        print("🇱🇰 Loading your Sinhala model...")
        if self.setup_sinhala_model():
            print("   ✅ Sinhala ready!")
        else:
            print("   ❌ Sinhala model not available")
            
        # Load English model  
        print("🇺🇸 Loading English model...")
        if self.setup_english_model():
            print("   ✅ English ready!")
        else:
            print("   ❌ English model failed")
        
        print("\\n✅ Models loaded!")
        
    def setup_sinhala_model(self):
        """Setup your trained Sinhala model"""
        try:
            if not os.path.exists(self.sinhala_model_path):
                return False
                
            self.sinhala_model = WhisperForConditionalGeneration.from_pretrained(
                self.sinhala_model_path, local_files_only=True, torch_dtype=torch.float32
            )
            self.sinhala_processor = WhisperProcessor.from_pretrained(
                self.sinhala_model_path, local_files_only=True
            )
            self.sinhala_model.eval()
            self.sinhala_ready = True
            return True
        except:
            return False
    
    def transcribe_sinhala(self, audio):
        """Transcribe using your Sinhala model"""
        if not self.sinhala_ready:
            return None
            
        try:
            features = self.sinhala_processor(audio, sampling_rate=self.sample_rate, return_tensors="pt").input_features
            with torch.no_grad():
                ids = self.sinhala_model.generate(features, language="si", task="transcribe", max_length=448)
            return self.sinhala_processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
        except:
            return None
    
    def setup_english_model(self):
        """Load English Whisper model directly"""
        try:
            self.english_processor = WhisperProcessor.from_pretrained("openai/whisper-small")
            self.english_model = WhisperForConditionalGeneration.from_pretrained(
                "openai/whisper-small", torch_dtype=torch.float32
            )
            self.english_model.eval()
            self.english_ready = True
            return True
        except Exception as e:
            print(f"   English load error: {e}")
            return False

    def transcribe_english(self, audio):
        """Transcribe using English model directly"""
        if not self.english_ready:
            return None
        try:
            features = self.english_processor(
                audio, sampling_rate=self.sample_rate, return_tensors="pt"
            ).input_features
            with torch.no_grad():
                ids = self.english_model.generate(
                    features, language="en", task="transcribe", max_length=448
                )
            return self.english_processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
        except Exception as e:
            return None
    
    def has_sinhala_chars(self, text):
        """Check for Sinhala script"""
        return any(0x0D80 <= ord(c) <= 0x0DFF for c in text or "")
    
    def is_garbage(self, text):
        """Check if text is repetitive garbage"""
        if not text or len(text.strip()) < 2:
            return True
            
        # Check character repetition
        clean = text.replace(' ', '')
        if len(clean) >= 8:
            char_counts = {}
            for c in clean:
                char_counts[c] = char_counts.get(c, 0) + 1
            max_rep = max(char_counts.values()) if char_counts else 0
            if max_rep / len(clean) > 0.4:  # >40% repetition
                return True
                
        return False
    
    def detect_language_and_transcribe(self, audio):
        """Smart language detection"""
        
        # Test both models
        sinhala_result = self.transcribe_sinhala(audio) if self.sinhala_ready else None
        english_result = self.transcribe_english(audio)
        
        print(f"\\n🔍 Language detection:")
        
        # Analyze Sinhala result
        sinhala_good = sinhala_result and not self.is_garbage(sinhala_result)
        sinhala_has_script = sinhala_result and self.has_sinhala_chars(sinhala_result)
        
        if sinhala_result:
            status = "✅ Good" if sinhala_good else "❌ Poor"
            script = f"(Has Sinhala: {sinhala_has_script})"
            print(f"   🇱🇰 Sinhala: {status} {script} - \"{sinhala_result[:30]}...\"")
        else:
            print(f"   🇱🇰 Sinhala: ❌ Unavailable")
            
        # Analyze English result  
        english_good = english_result and not self.is_garbage(english_result)
        english_no_sinhala = english_result and not self.has_sinhala_chars(english_result)
        
        if english_result:
            status = "✅ Good" if english_good else "❌ Poor"  
            script = f"(Pure English: {english_no_sinhala})"
            print(f"   🇺🇸 English: {status} {script} - \"{english_result[:30]}...\"")
        else:
            print(f"   🇺🇸 English: ❌ Failed")
        
        # DECISION LOGIC
        print(f"\\n🧠 Decision:")
        
        # Priority 1: Good Sinhala with Sinhala script
        if sinhala_good and sinhala_has_script:
            print(f"   → Input detected as SINHALA (contains Sinhala script)")
            return sinhala_result, "🇱🇰 Sinhala (Your Model)"
            
        # Priority 2: Good English without Sinhala script  
        elif english_good and english_no_sinhala:
            print(f"   → Input detected as ENGLISH (pure English)")
            return english_result, "🇺🇸 English"
            
        # Priority 3: Any good quality result
        elif sinhala_good:
            print(f"   → Using Sinhala result (better quality)")
            return sinhala_result, "🇱🇰 Sinhala (Quality-based)"
        elif english_good:
            print(f"   → Using English result (better quality)")
            return english_result, "🇺🇸 English (Quality-based)"
            
        # Fallback: Best available
        else:
            if sinhala_result and english_result:
                print(f"   → Both poor quality - using Sinhala")
                return sinhala_result, "🇱🇰 Sinhala (Fallback)"
            elif english_result:
                print(f"   → Using English fallback")
                return english_result, "🇺🇸 English (Fallback)"
            else:
                print(f"   → No clear result")
                return "No speech detected", "❓ Unknown"
    
    def record_and_process(self):
        """Record and process speech"""
        print("\\n🔴 Recording 3 seconds... speak now!")
        
        # Record
        audio = sd.rec(int(3 * self.sample_rate), samplerate=self.sample_rate, channels=1, dtype='float32')
        sd.wait()
        
        # Check level
        audio_flat = audio.flatten()
        level = np.max(np.abs(audio_flat))
        print(f"📊 Audio level: {level:.4f}")
        
        if level < 0.01:
            print("⚠️ Too quiet!")
            return
            
        # Normalize
        audio_flat = audio_flat / level * 0.8 if level > 0 else audio_flat
        
        # Process
        text, language_info = self.detect_language_and_transcribe(audio_flat)
        
        # Show result
        print("\\n" + "="*60)
        print(f"🎯 RESULT: {language_info}")
        print(f"💬 \"{text}\"")
        print("="*60)
    
    def run(self):
        """Main interactive loop"""
        print("🎯 Simple Language STT")
        print("🎤 Detects your language automatically")
        print("="*40)
        
        self.load_models()
        
        if not self.sinhala_ready:
            print("\\n⚠️ Note: Using English-only mode (Sinhala model not found)")
            
        print("\\nPress ENTER to test (or 'quit')\\n")
        
        while True:
            try:
                cmd = input("🎤 ").strip() 
                if cmd.lower() in ['quit', 'q', 'exit']:
                    break
                self.record_and_process()
            except KeyboardInterrupt:
                break
                
        print("👋 Goodbye!")

if __name__ == "__main__":
    stt = SimpleLanguageSTT()
    stt.run()