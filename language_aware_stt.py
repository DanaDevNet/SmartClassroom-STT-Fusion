#!/usr/bin/env python3
"""
Language-Aware Sinhala STT - Proper Language Detection
Detects input language and provides correct transcription
"""

import torch
import numpy as np
import sounddevice as sd
import os
from transformers import (
    WhisperForConditionalGeneration,
    WhisperProcessor,
    pipeline
)
import warnings
warnings.filterwarnings("ignore")

class LanguageAwareSTT:
    def __init__(self):
        # Setup
        self.sample_rate = 16000
        self.record_duration = 3
        
        # Model paths
        self.custom_sinhala_path = "/Users/dananjayaariyasena/Desktop/SInhala STT checkpoint-500"
        self.fallback_model = "openai/whisper-small"
        
        # Models
        self.sinhala_model = None
        self.sinhala_processor = None
        self.english_pipe = None
        
        # Status
        self.sinhala_loaded = False
        
    def load_models(self):
        """Load both Sinhala and English models"""
        print("🚀 Loading Language-Aware STT Models...")
        print("="*50)
        
        # 1. Load custom Sinhala model
        print("🇱🇰 Loading custom Sinhala model...")
        if self.load_sinhala_model():
            print("   ✅ Sinhala model ready!")
            self.sinhala_loaded = True
        else:
            print("   ⚠️ Sinhala model not available - will use fallback")
            
        # 2. Load English model
        print("🇺🇸 Loading English model...")
        try:
            device = 0 if torch.cuda.is_available() else "cpu"
            torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            
            self.english_pipe = pipeline(
                "automatic-speech-recognition",
                model=self.fallback_model,
                torch_dtype=torch_dtype,
                device=device
            )
            print("   ✅ English model ready!")
        except Exception as e:
            print(f"   ❌ English model failed: {e}")
            
        print("\\n" + "="*50)
        if self.sinhala_loaded:
            print("🎉 READY: Both Sinhala & English models loaded!")
        else:
            print("⚠️ READY: English only (no custom Sinhala model)")
        print("="*50)
    
    def load_sinhala_model(self):
        """Load your custom Sinhala model"""
        try:
            # Check if model exists
            if not os.path.exists(self.custom_sinhala_path):
                return False
                
            config_path = os.path.join(self.custom_sinhala_path, "config.json")
            if not os.path.exists(config_path):
                return False
                
            # Check for model file
            model_files = ["model.safetensors", "pytorch_model.bin"]
            model_found = False
            for model_file in model_files:
                model_path = os.path.join(self.custom_sinhala_path, model_file)
                if os.path.exists(model_path):
                    model_found = True
                    break
                    
            if not model_found:
                return False
            
            # Load the model
            self.sinhala_model = WhisperForConditionalGeneration.from_pretrained(
                self.custom_sinhala_path,
                local_files_only=True,
                torch_dtype=torch.float32
            )
            
            self.sinhala_processor = WhisperProcessor.from_pretrained(
                self.custom_sinhala_path,
                local_files_only=True
            )
            
            self.sinhala_model.eval()
            return True
            
        except Exception as e:
            print(f"      Error: {e}")
            return False
    
    def transcribe_sinhala(self, audio):
        """Transcribe using custom Sinhala model"""
        if not self.sinhala_loaded:
            return None
            
        try:
            # Process audio
            input_features = self.sinhala_processor(
                audio,
                sampling_rate=self.sample_rate,
                return_tensors="pt"
            ).input_features
            
            # Generate with Sinhala language forced
            with torch.no_grad():
                predicted_ids = self.sinhala_model.generate(
                    input_features,
                    max_length=448,
                    num_beams=2,
                    early_stopping=True,
                    language="si",  # Force Sinhala
                    task="transcribe"
                )
            
            # Decode
            text = self.sinhala_processor.batch_decode(
                predicted_ids,
                skip_special_tokens=True
            )[0].strip()
            
            return text
            
        except Exception as e:
            print(f"Sinhala transcription error: {e}")
            return None
    
    def transcribe_english(self, audio):
        """Transcribe using English model"""
        try:
            result = self.english_pipe(audio, generate_kwargs={"language": "en", "task": "transcribe"})
            return result["text"].strip()
        except Exception as e:
            print(f"English transcription error: {e}")
            return None
    
    def detect_language_from_audio(self, audio):
        """Detect language by testing both models and comparing results"""
        
        # Get both transcriptions
        sinhala_text = None
        english_text = None
        
        if self.sinhala_loaded:
            sinhala_text = self.transcribe_sinhala(audio)
            
        english_text = self.transcribe_english(audio)
        
        # Analyze the results to determine language
        return self.determine_input_language(sinhala_text, english_text)
    
    def has_sinhala_script(self, text):
        """Check if text contains Sinhala characters"""
        if not text:
            return False
        return any(0x0D80 <= ord(char) <= 0x0DFF for char in text)
    
    def is_meaningful_text(self, text):
        """Check if text is meaningful (not garbage)"""
        if not text or len(text.strip()) < 2:
            return False
            
        # Check for repetitive patterns
        clean = text.replace(' ', '').replace('.', '').replace(',', '')
        if len(clean) < 3:
            return True
            
        # Character repetition check
        char_counts = {}
        for char in clean:
            char_counts[char] = char_counts.get(char, 0) + 1
        
        if char_counts:
            max_count = max(char_counts.values())
            if max_count / len(clean) > 0.4:  # >40% repetition is garbage
                return False
        
        # Word repetition check
        words = text.split()
        if len(words) >= 3:
            if len(set(words)) / len(words) < 0.5:  # <50% unique words
                return False
        
        return True
    
    def calculate_transcription_confidence(self, text):
        """Calculate confidence score for transcription"""
        if not self.is_meaningful_text(text):
            return 0
            
        score = 50
        words = text.split()
        
        # Length bonus
        if 1 <= len(words) <= 12:
            score += 20
        
        # Word diversity
        if len(words) >= 2:
            unique_ratio = len(set(words)) / len(words)
            score += int(unique_ratio * 20)
        
        # Actual content bonus
        if len(words) >= 2 and all(len(word) >= 2 for word in words):
            score += 10
            
        return min(score, 100)
    
    def determine_input_language(self, sinhala_text, english_text):
        """Determine which language was actually spoken"""
        
        # Calculate confidence for each
        sinhala_confidence = 0
        english_confidence = 0
        
        if sinhala_text:
            sinhala_confidence = self.calculate_transcription_confidence(sinhala_text)
            # Bonus if it contains actual Sinhala script
            if self.has_sinhala_script(sinhala_text):
                sinhala_confidence += 30
                
        if english_text:
            english_confidence = self.calculate_transcription_confidence(english_text)
            # Penalty if English model produces Sinhala (wrong language)
            if self.has_sinhala_script(english_text):
                english_confidence -= 20
        
        print(f"\\n🔍 Language Detection Analysis:")
        if sinhala_text:
            has_si_script = self.has_sinhala_script(sinhala_text)
            print(f"   🇱🇰 Sinhala: {sinhala_confidence}/100 - \"{sinhala_text[:30]}{'...' if len(sinhala_text) > 30 else ''}\" (Script: {has_si_script})")
        if english_text:
            has_si_script_en = self.has_sinhala_script(english_text)
            print(f"   🇺🇸 English: {english_confidence}/100 - \"{english_text[:30]}{'...' if len(english_text) > 30 else ''}\" (Script: {has_si_script_en})")
        
        # Decision logic
        if sinhala_confidence > english_confidence and sinhala_confidence >= 40:
            return "sinhala", sinhala_text, sinhala_confidence
        elif english_confidence >= 40:
            return "english", english_text, english_confidence
        else:
            # Both are poor quality, choose the better one if any
            if sinhala_text and english_text:
                if sinhala_confidence >= english_confidence:
                    return "sinhala", sinhala_text, sinhala_confidence
                else:
                    return "english", english_text, english_confidence
            elif sinhala_text:
                return "sinhala", sinhala_text, sinhala_confidence
            elif english_text:
                return "english", english_text, english_confidence
            else:
                return "unknown", "No speech detected", 0
    
    def record_audio(self):
        """Record audio from microphone"""
        print(f"\\n🔴 Recording {self.record_duration} seconds... speak now!")
        
        audio = sd.rec(
            int(self.record_duration * self.sample_rate),
            samplerate=self.sample_rate,
            channels=1,
            dtype='float32'
        )
        sd.wait()
        
        audio_flat = audio.flatten()
        level = np.max(np.abs(audio_flat))
        
        print(f"📊 Audio level: {level:.4f}")
        
        if level < 0.01:
            print("⚠️ Audio too quiet - try speaking louder!")
            return None
        
        # Normalize
        if level > 0:
            audio_flat = audio_flat / level * 0.85
        
        return audio_flat
    
    def process_speech(self, audio):
        """Process speech and return appropriate transcription"""
        print("🎯 Processing speech...")
        
        # Detect language and get transcription
        language, text, confidence = self.detect_language_from_audio(audio)
        
        # Format result
        if language == "sinhala":
            lang_info = "🇱🇰 Sinhala (Custom Model)"
        elif language == "english":
            lang_info = "🇺🇸 English"
        else:
            lang_info = "❓ Unknown"
        
        quality = "Excellent" if confidence >= 80 else "Good" if confidence >= 60 else "Fair" if confidence >= 40 else "Poor"
        
        return text, f"{lang_info} ({quality})", confidence
    
    def run_interactive(self):
        """Main interactive loop"""
        print("🎯 Language-Aware Sinhala & English STT")
        print("✨ Detects your language and gives correct transcription")
        print("="*60)
        
        self.load_models()
        
        print("\\n💡 Instructions:")
        print("• Press ENTER to record 3 seconds")
        print("• Speak in Sinhala → Get Sinhala transcription 🇱🇰")
        print("• Speak in English → Get English transcription 🇺🇸")
        print("• Type 'quit' to exit\\n")
        
        while True:
            try:
                cmd = input("🎤 Press ENTER to record (or 'quit'): ").strip()
                
                if cmd.lower() in ['quit', 'q', 'exit']:
                    break
                
                # Record and process
                audio = self.record_audio()
                if audio is None:
                    continue
                
                text, info, confidence = self.process_speech(audio)
                
                # Display result
                print("\\n" + "="*60)
                print(f"🎤 DETECTED: {info}")
                print(f"💬 \"{text}\"")
                print(f"📊 Confidence: {confidence}/100")
                print("="*60 + "\\n")
                
            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"❌ Error: {e}")
        
        print("\\n👋 Goodbye!")

if __name__ == "__main__":
    stt = LanguageAwareSTT()
    stt.run_interactive()