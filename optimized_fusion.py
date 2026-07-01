#!/usr/bin/env python3
"""
Optimized Sinhala STT Fusion - Works with Your Trained Model
Includes automatic model discovery and quality-first selection
"""

import torch
import numpy as np
import sounddevice as sd
import os
import json
import glob
from transformers import (
    WhisperForConditionalGeneration,
    WhisperProcessor,
    pipeline
)
import warnings
warnings.filterwarnings("ignore")

class OptimizedSinhalaFusion:
    def __init__(self):
        # Setup
        self.sample_rate = 16000
        self.record_duration = 3
        
        # Model paths
        self.checkpoint_dir = "/Users/dananjayaariyasena/Desktop/SInhala STT checkpoint-500"
        self.fallback_model = "openai/whisper-small"
        
        # Models
        self.custom_model = None
        self.custom_processor = None
        self.fallback_pipe = None
        
        # Status
        self.custom_loaded = False
        
    def discover_model_files(self):
        """Smart search for model files in various locations"""
        print("🔍 Searching for trained Sinhala model...")
        
        search_locations = [
            self.checkpoint_dir,
            os.path.join(self.checkpoint_dir, "test_model"),
            "/Users/dananjayaariyasena/Desktop/sttsinhala",  # Common location
            "/Users/dananjayaariyasena/Downloads",  # Downloads folder
        ]
        
        model_patterns = [
            "pytorch_model.bin",
            "model.safetensors", 
            "pytorch_model.safetensors",
            "whisper-*.bin",
            "*sinhala*.bin"
        ]
        
        found_models = []
        
        for location in search_locations:
            if not os.path.exists(location):
                continue
                
            print(f"   📁 Checking: {location}")
            
            for pattern in model_patterns:
                search_path = os.path.join(location, "**", pattern) if "**" not in pattern else os.path.join(location, pattern)
                matches = glob.glob(search_path, recursive=True)
                
                for match in matches:
                    if os.path.isfile(match):
                        size_mb = os.path.getsize(match) / (1024 * 1024)
                        if size_mb > 100:  # Model files are usually >100MB
                            found_models.append((match, size_mb))
                            print(f"      ✅ Found: {os.path.basename(match)} ({size_mb:.1f} MB)")
        
        return found_models
    
    def try_load_custom_model(self, model_path=None):
        """Attempt to load your custom Sinhala model"""
        
        if model_path:
            # Specific model file provided
            model_dir = os.path.dirname(model_path)
        else:
            # Use checkpoint directory
            model_dir = self.checkpoint_dir
        
        try:
            print(f"   🚀 Loading from: {model_dir}")
            
            # Check for essential files
            config_path = os.path.join(model_dir, "config.json")
            if not os.path.exists(config_path):
                print("      ❌ config.json not found")
                return False
            
            # Load the model
            self.custom_model = WhisperForConditionalGeneration.from_pretrained(
                model_dir,
                local_files_only=True,
                torch_dtype=torch.float32  # Use float32 for CPU compatibility
            )
            
            self.custom_processor = WhisperProcessor.from_pretrained(
                model_dir,
                local_files_only=True
            )
            
            self.custom_model.eval()
            self.custom_loaded = True
            
            print("      ✅ Custom Sinhala model loaded!")
            return True
            
        except Exception as e:
            print(f"      ❌ Error: {e}")
            return False
    
    def load_models(self):
        """Load all available models"""
        print("🚀 Loading Optimized Sinhala STT Fusion...")
        print("="*50)
        
        # 1. Search for your trained model
        found_models = self.discover_model_files()
        
        if found_models:
            print(f"\\n📦 Found {len(found_models)} potential model(s)")
            
            # Try to load the largest model first (likely the best one)
            found_models.sort(key=lambda x: x[1], reverse=True)
            
            for model_path, size_mb in found_models:
                model_dir = os.path.dirname(model_path)
                print(f"\\n🎯 Attempting to load: {os.path.basename(model_path)} ({size_mb:.1f} MB)")
                
                if self.try_load_custom_model(model_dir):
                    break
                
        else:
            print("\\n⚠️ No custom model files found")
            
        # 2. Load fallback model
        print("\\n🔄 Loading fallback Whisper model...")
        try:
            device = 0 if torch.cuda.is_available() else "cpu"
            torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            
            self.fallback_pipe = pipeline(
                "automatic-speech-recognition",
                model=self.fallback_model,
                torch_dtype=torch_dtype,
                device=device
            )
            print("   ✅ Fallback model ready")
        except Exception as e:
            print(f"   ❌ Fallback model error: {e}")
        
        # Status summary
        print("\\n" + "="*50)
        if self.custom_loaded:
            print("🏆 STATUS: Custom Sinhala model LOADED + Fallback ready")
        else:
            print("⚠️ STATUS: Using fallback models only")
        print("="*50)
    
    def transcribe_custom(self, audio):
        """Use your trained Sinhala model"""
        if not self.custom_loaded:
            return None, 0
        
        try:
            # Process audio
            input_features = self.custom_processor(
                audio,
                sampling_rate=self.sample_rate,
                return_tensors="pt"
            ).input_features
            
            # Generate with your trained model
            with torch.no_grad():
                predicted_ids = self.custom_model.generate(
                    input_features,
                    max_length=448,
                    num_beams=2,  # Lower beams for speed
                    early_stopping=True,
                    language="si",
                    task="transcribe"
                )
            
            # Decode result
            text = self.custom_processor.batch_decode(
                predicted_ids,
                skip_special_tokens=True
            )[0].strip()
            
            score = self.score_quality(text)
            
            return text, score
            
        except Exception as e:
            print(f"Custom model error: {e}")
            return None, 0
    
    def transcribe_fallback(self, audio):
        """Use fallback Whisper models"""
        results = []
        
        methods = [
            {"name": "Auto", "args": {"task": "transcribe"}},
            {"name": "English", "args": {"language": "en", "task": "transcribe"}}, 
            {"name": "Sinhala", "args": {"language": "si", "task": "transcribe"}}
        ]
        
        for method in methods:
            try:
                result = self.fallback_pipe(audio, generate_kwargs=method["args"])
                text = result["text"].strip()
                score = self.score_quality(text)
                results.append((text, method["name"], score))
            except Exception as e:
                print(f"   {method['name']} failed: {e}")
        
        return results
    
    def score_quality(self, text):
        """Advanced quality scoring for transcriptions"""
        if not text or len(text.strip()) < 2:
            return 0
        
        # Check for garbage patterns
        if self.is_garbage_text(text):
            return 0
        
        score = 40
        words = text.split()
        word_count = len(words)
        
        # Length scoring
        if 1 <= word_count <= 12:
            score += 25
        elif word_count > 12:
            score += 15
        
        # Word diversity
        if word_count >= 2:
            unique_ratio = len(set(words)) / word_count
            score += int(unique_ratio * 25)
        
        # Sinhala script bonus
        if self.has_sinhala_chars(text) and not self.is_garbage_text(text):
            score += 20
        
        # Penalize very short single words
        if word_count == 1 and len(text) < 4:
            score = max(score - 20, 10)
        
        return min(score, 100)
    
    def is_garbage_text(self, text):
        """Detect repetitive garbage"""
        if not text:
            return True
            
        # Remove spaces for analysis
        clean = text.replace(' ', '').replace('.', '').replace(',', '')
        
        if len(clean) < 3:
            return False
        
        # Character repetition check
        char_counts = {}
        for char in clean:
            char_counts[char] = char_counts.get(char, 0) + 1
        
        if char_counts:
            max_count = max(char_counts.values())
            if max_count / len(clean) > 0.4:  # >40% repetition
                return True
        
        # Word repetition check
        words = text.split()
        if len(words) >= 3:
            unique_ratio = len(set(words)) / len(words)
            if unique_ratio < 0.5:  # <50% unique
                return True
        
        # Known garbage patterns
        garbage_patterns = ["න්න්න්", "ම්ම්ම්", "ල්ල්ල්"]
        for pattern in garbage_patterns:
            if pattern in text:
                return True
        
        return False
    
    def has_sinhala_chars(self, text):
        """Check for Sinhala Unicode characters"""
        return any(0x0D80 <= ord(char) <= 0x0DFF for char in text)
    
    def fusion_transcribe(self, audio):
        """Main fusion transcription logic"""
        print("\\n🎯 Running fusion transcription...")
        
        all_results = []
        
        # Method 1: Custom trained model (highest priority)
        if self.custom_loaded:
            print("   🏆 Testing custom Sinhala model...")
            custom_text, custom_score = self.transcribe_custom(audio)
            if custom_text:
                all_results.append((custom_text, "Custom-Trained", custom_score))
                print(f"      Custom: {custom_score}/100 - \"{custom_text[:35]}{'...' if len(custom_text) > 35 else ''}\"")
        
        # Method 2: Fallback models
        print("   🔄 Testing fallback models...")
        fallback_results = self.transcribe_fallback(audio)
        for text, method, score in fallback_results:
            all_results.append((text, f"Fallback-{method}", score))
            print(f"      {method}: {score}/100 - \"{text[:35]}{'...' if len(text) > 35 else ''}\"")
        
        # Select best result
        return self.select_best_result(all_results)
    
    def select_best_result(self, results):
        """Select the highest quality transcription"""
        if not results:
            return "No speech detected", "Failed", 0
        
        # Filter out garbage (score 0)
        good_results = [(text, method, score) for text, method, score in results if score > 0]
        
        if not good_results:
            # All garbage - return least bad
            text, method, score = results[0] if results else ("", "", 0)
            return text, f"{method} (Poor Quality)", score
        
        # Sort by quality (best first)
        good_results.sort(key=lambda x: x[2], reverse=True)
        
        best_text, best_method, best_score = good_results[0]
        
        # Determine language and quality
        is_sinhala = self.has_sinhala_chars(best_text)
        lang_flag = "🇱🇰 Sinhala" if is_sinhala else "🇺🇸 English"
        
        if best_score >= 80:
            quality = "Excellent"
        elif best_score >= 65:
            quality = "Good"
        elif best_score >= 45:
            quality = "Fair"
        else:
            quality = "Poor"
        
        info = f"{lang_flag} ({best_method}, {quality})"
        
        return best_text, info, best_score
    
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
        
        if level < 0.008:
            print("⚠️ Audio too quiet - try speaking louder!")
            return None
        
        # Normalize
        if level > 0:
            audio_flat = audio_flat / level * 0.85
        
        return audio_flat
    
    def run_interactive(self):
        """Main interactive loop"""
        print("🎯 Optimized Sinhala STT Fusion System")
        print("✨ Integrates Your Trained Model + Quality Filtering")
        print("="*60)
        
        self.load_models()
        
        print("\\n💡 Instructions:")
        print(f"• Press ENTER to record {self.record_duration} seconds")
        print("• Works with Sinhala and English")
        print("• Custom model gets priority when available")
        print("• Quality filtering prevents garbage")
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
                
                text, info, score = self.fusion_transcribe(audio)
                
                # Display result
                print("\\n" + "="*65)
                print(f"🎤 RESULT: {info}")
                print(f"💬 \"{text}\"")
                print(f"📊 Quality Score: {score}/100")
                print("="*65 + "\\n")
                
            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"❌ Error: {e}")
        
        print("\\n👋 Goodbye!")

if __name__ == "__main__":
    fusion = OptimizedSinhalaFusion()
    fusion.run_interactive()