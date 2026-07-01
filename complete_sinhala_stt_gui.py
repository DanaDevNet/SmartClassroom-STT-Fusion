#!/usr/bin/env python3
"""
🎯 Complete Sinhala STT Fusion GUI
Integrates your custom trained model with quality-first selection
"""

import torch
import numpy as np
import sounddevice as sd
import tkinter as tk
from tkinter import scrolledtext, messagebox, ttk
import threading
import queue
import time
import os
import glob
from transformers import (
    WhisperForConditionalGeneration,
    WhisperProcessor,
    pipeline
)
import warnings
warnings.filterwarnings("ignore")

class CompleteSinhalaSTTGUI:
    def __init__(self):
        # Configuration
        self.sample_rate = 16000
        self.record_duration = 3
        
        # Model paths
        self.checkpoint_dir = "/Users/dananjayaariyasena/Desktop/SInhala STT checkpoint-500"
        self.fallback_model = "openai/whisper-small"
        
        # Models
        self.custom_model = None
        self.custom_processor = None
        self.fallback_pipe = None
        
        # State
        self.custom_loaded = False
        self.is_recording = False
        self.models_loaded = False
        
        # GUI
        self.root = None
        self.setup_gui()
        
    def setup_gui(self):
        """Create the complete user interface"""
        self.root = tk.Tk()
        self.root.title("🎯 Complete Sinhala STT Fusion System")
        self.root.geometry("800x600")
        self.root.configure(bg='#1e1e1e')
        
        # Header
        header_frame = tk.Frame(self.root, bg='#1e1e1e')
        header_frame.pack(fill='x', padx=20, pady=10)
        
        title = tk.Label(header_frame, text="🎤 Advanced Sinhala Speech-to-Text", 
                        font=('Arial', 20, 'bold'), bg='#1e1e1e', fg='white')
        title.pack()
        
        subtitle = tk.Label(header_frame, text="✨ Your Trained Model + Quality Fusion + Garbage Filtering", 
                          font=('Arial', 12), bg='#1e1e1e', fg='#cccccc')
        subtitle.pack()
        
        # Status section
        status_frame = tk.Frame(self.root, bg='#2d2d2d', relief='ridge', bd=1)
        status_frame.pack(fill='x', padx=20, pady=5)
        
        tk.Label(status_frame, text="🔧 System Status:", 
                font=('Arial', 12, 'bold'), bg='#2d2d2d', fg='white').pack(anchor='w', padx=10, pady=(5,0))
        
        self.custom_status = tk.Label(status_frame, text="🔄 Custom Model: Loading...", 
                                    font=('Arial', 10), bg='#2d2d2d', fg='yellow')
        self.custom_status.pack(anchor='w', padx=20)
        
        self.fallback_status = tk.Label(status_frame, text="🔄 Fallback Models: Loading...", 
                                      font=('Arial', 10), bg='#2d2d2d', fg='yellow')
        self.fallback_status.pack(anchor='w', padx=20, pady=(0,5))
        
        # Control section
        control_frame = tk.Frame(self.root, bg='#1e1e1e')
        control_frame.pack(pady=15)
        
        self.record_btn = tk.Button(control_frame, text="🔴 Record 3 Seconds", 
                                  font=('Arial', 16, 'bold'), width=18, height=2,
                                  bg='#ff4444', fg='white', state='disabled',
                                  command=self.record_audio)
        self.record_btn.pack(side=tk.LEFT, padx=10)
        
        clear_btn = tk.Button(control_frame, text="🗑️ Clear", 
                            font=('Arial', 14), width=10, height=2,
                            bg='#666666', fg='white', command=self.clear_results)
        clear_btn.pack(side=tk.LEFT, padx=5)
        
        # Info section
        info_frame = tk.Frame(self.root, bg='#1e1e1e')
        info_frame.pack(fill='x', padx=20, pady=5)
        
        info_text = '''💡 How it works: Tests your custom trained model + fallback models
🏆 Selects best quality result automatically | 🚫 Filters out garbage repetition'''
        
        tk.Label(info_frame, text=info_text, font=('Arial', 10), 
                bg='#1e1e1e', fg='#bbbbbb', justify='left').pack(anchor='w')
        
        # Results section
        results_frame = tk.Frame(self.root, bg='#1e1e1e')
        results_frame.pack(fill='both', expand=True, padx=20, pady=10)
        
        tk.Label(results_frame, text="📝 Transcription Results & Quality Analysis:", 
                font=('Arial', 13, 'bold'), bg='#1e1e1e', fg='white').pack(anchor='w')
        
        # Results display with syntax highlighting
        self.results_text = scrolledtext.ScrolledText(results_frame, 
                                                    font=('Consolas', 11), 
                                                    height=18, 
                                                    bg='#0d1117', fg='#f0f6fc',
                                                    insertbackground='white',
                                                    selectbackground='#264f78')
        self.results_text.pack(fill='both', expand=True)
        
        # Configure text tags for color coding
        self.results_text.tag_configure("excellent", foreground="#00ff88")  # Green
        self.results_text.tag_configure("good", foreground="#ffd700")       # Gold  
        self.results_text.tag_configure("fair", foreground="#ff9500")       # Orange
        self.results_text.tag_configure("poor", foreground="#ff4444")       # Red
        self.results_text.tag_configure("custom", foreground="#00ddff")     # Cyan
        self.results_text.tag_configure("fallback", foreground="#bb88ff")   # Purple
        self.results_text.tag_configure("header", foreground="#ffffff", font=('Arial', 12, 'bold'))
        
        # Progress bar
        self.progress = ttk.Progressbar(self.root, mode='indeterminate')
        self.progress.pack(fill='x', padx=20, pady=(0,10))
        
        # Start model loading
        self.add_result("🚀 Starting Complete Sinhala STT Fusion System...", "header")
        self.add_result("=" * 60, "header")
        
        threading.Thread(target=self.load_models_async, daemon=True).start()
    
    def add_result(self, text, tag=None):
        """Add text to results with color coding"""
        self.results_text.insert(tk.END, text + "\\n")
        if tag:
            start = self.results_text.index(f"end-{len(text)+1}c")
            end = self.results_text.index("end-1c")
            self.results_text.tag_add(tag, start, end)
        self.results_text.see(tk.END)
        self.root.update_idletasks()
    
    def find_best_model(self):
        """Find the best available model"""
        search_locations = [
            self.checkpoint_dir,
            "/Users/dananjayaariyasena/Desktop/sttsinhala/whisper-small-sinhala_v3",
            "/Users/dananjayaariyasena/Desktop/Sinhala_STT/whisper-small-sinhala_v3"
        ]
        
        for location in search_locations:
            if os.path.exists(location):
                # Check for model files
                model_files = ["model.safetensors", "pytorch_model.bin"]
                config_file = os.path.join(location, "config.json")
                
                if os.path.exists(config_file):
                    for model_file in model_files:
                        model_path = os.path.join(location, model_file)
                        if os.path.exists(model_path):
                            size_mb = os.path.getsize(model_path) / (1024 * 1024)
                            if size_mb > 100:  # Valid model size
                                return location, size_mb
        
        return None, 0
    
    def load_models_async(self):
        """Load models in background thread"""
        self.progress.start(10)
        
        try:
            # 1. Try to find and load custom model
            self.add_result("🔍 Searching for your trained Sinhala model...")
            
            model_location, size_mb = self.find_best_model()
            
            if model_location:
                self.add_result(f"✅ Found model at: {model_location} ({size_mb:.1f} MB)", "custom")
                self.add_result("🚀 Loading custom trained Sinhala model...", "custom")
                
                if self.load_custom_model(model_location):
                    self.custom_status.config(text="✅ Custom Model: LOADED (Your Trained Model)", fg='#00ff88')
                    self.add_result("🏆 SUCCESS: Your trained Sinhala model loaded!", "excellent")
                    self.custom_loaded = True
                else:
                    self.custom_status.config(text="❌ Custom Model: Failed to load", fg='#ff4444')
                    self.add_result("❌ Failed to load custom model", "poor")
                    
            else:
                self.custom_status.config(text="⚠️ Custom Model: Not found", fg='#ffd700')
                self.add_result("⚠️ Custom trained model not found - using fallback only", "fair")
            
            # 2. Load fallback models
            self.add_result("\\n🔄 Loading fallback Whisper models...", "fallback")
            
            device = 0 if torch.cuda.is_available() else "cpu"
            torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            
            self.fallback_pipe = pipeline(
                "automatic-speech-recognition",
                model=self.fallback_model,
                torch_dtype=torch_dtype,
                device=device
            )
            
            self.fallback_status.config(text="✅ Fallback Models: Ready", fg='#00ff88')
            self.add_result("✅ Fallback models loaded successfully", "good")
            
            # 3. System ready
            self.models_loaded = True
            self.record_btn.config(state='normal', bg='#00aa44')
            
            self.add_result("\\n" + "=" * 60, "header")
            if self.custom_loaded:
                self.add_result("🎉 SYSTEM READY: Custom + Fallback Models Loaded!", "excellent")
                self.add_result("🏆 Your trained model will be prioritized for Sinhala", "custom")
            else:
                self.add_result("⚠️ SYSTEM READY: Fallback Models Only", "fair")
                self.add_result("💡 Quality filtering will prevent garbage results", "good")
            
            self.add_result("\\n🎤 Click 'Record' to start transcription!", "header")
            
        except Exception as e:
            self.add_result(f"❌ Error loading models: {e}", "poor")
            messagebox.showerror("Error", f"Failed to load models:\\n{e}")
        finally:
            self.progress.stop()
    
    def load_custom_model(self, model_path):
        """Load the custom trained model"""
        try:
            self.custom_model = WhisperForConditionalGeneration.from_pretrained(
                model_path,
                local_files_only=True,
                torch_dtype=torch.float32
            )
            
            self.custom_processor = WhisperProcessor.from_pretrained(
                model_path,
                local_files_only=True
            )
            
            self.custom_model.eval()
            return True
            
        except Exception as e:
            self.add_result(f"Custom model load error: {e}", "poor")
            return False
    
    def score_quality(self, text):
        """Quality scoring system"""
        if not text or len(text.strip()) < 2:
            return 0
        
        if self.is_garbage(text):
            return 0
        
        score = 40
        words = text.split()
        word_count = len(words)
        
        # Length scoring
        if 1 <= word_count <= 12:
            score += 25
        elif word_count > 12:
            score += 15
        
        # Diversity scoring
        if word_count >= 2:
            unique_ratio = len(set(words)) / word_count
            score += int(unique_ratio * 25)
        
        # Sinhala bonus
        if self.has_sinhala_chars(text):
            score += 15
        
        return min(score, 100)
    
    def is_garbage(self, text):
        """Detect garbage patterns"""
        if not text:
            return True
            
        clean = text.replace(' ', '').replace('.', '').replace(',', '')
        if len(clean) < 3:
            return False
        
        # Character repetition
        char_counts = {}
        for char in clean:
            char_counts[char] = char_counts.get(char, 0) + 1
        
        if char_counts:
            max_count = max(char_counts.values())
            if max_count / len(clean) > 0.4:
                return True
        
        # Word repetition
        words = text.split()
        if len(words) >= 3:
            if len(set(words)) / len(words) < 0.5:
                return True
        
        return False
    
    def has_sinhala_chars(self, text):
        """Check for Sinhala unicode"""
        return any(0x0D80 <= ord(char) <= 0x0DFF for char in text)
    
    def transcribe_custom(self, audio):
        """Use custom trained model"""
        if not self.custom_loaded:
            return None, 0
        
        try:
            input_features = self.custom_processor(
                audio,
                sampling_rate=self.sample_rate,
                return_tensors="pt"
            ).input_features
            
            with torch.no_grad():
                predicted_ids = self.custom_model.generate(
                    input_features,
                    max_length=448,
                    num_beams=2,
                    early_stopping=True,
                    language="si",
                    task="transcribe"
                )
            
            text = self.custom_processor.batch_decode(
                predicted_ids,
                skip_special_tokens=True
            )[0].strip()
            
            score = self.score_quality(text)
            return text, score
            
        except Exception as e:
            self.add_result(f"Custom model error: {e}", "poor")
            return None, 0
    
    def transcribe_fallback_methods(self, audio):
        """Use fallback methods"""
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
                results.append((text, f"Fallback-{method['name']}", score))
            except Exception:
                pass
        
        return results
    
    def fusion_transcribe(self, audio):
        """Main fusion transcription"""
        self.add_result("\\n🎯 Running fusion transcription analysis...", "header")
        
        all_candidates = []
        
        # Test custom model first
        if self.custom_loaded:
            self.add_result("   🏆 Testing custom trained model...", "custom")
            custom_text, custom_score = self.transcribe_custom(audio)
            if custom_text:
                all_candidates.append((custom_text, "Custom-Trained", custom_score))
                result_preview = f'"{custom_text[:40]}{"..." if len(custom_text) > 40 else ""}"'
                self.add_result(f"      Custom: {custom_score}/100 - {result_preview}", 
                              "excellent" if custom_score >= 70 else "good")
        
        # Test fallback models
        self.add_result("   🔄 Testing fallback models...", "fallback")
        fallback_results = self.transcribe_fallback_methods(audio)
        
        for text, method, score in fallback_results:
            all_candidates.append((text, method, score))
            tag = "excellent" if score >= 70 else "good" if score >= 50 else "fair" if score >= 30 else "poor"
            method_name = method.replace("Fallback-", "")
            result_preview = f'"{text[:40]}{"..." if len(text) > 40 else ""}"'
            self.add_result(f"      {method_name}: {score}/100 - {result_preview}", tag)
        
        # Select best
        return self.select_best_candidate(all_candidates)
    
    def select_best_candidate(self, candidates):
        """Select the highest quality result"""
        if not candidates:
            return "No speech detected", "Failed", 0
        
        # Filter garbage
        good_candidates = [(text, method, score) for text, method, score in candidates if score > 0]
        
        if not good_candidates:
            text, method, score = candidates[0] if candidates else ("", "", 0)
            return text, f"{method} (Poor Quality)", score
        
        # Sort by score
        good_candidates.sort(key=lambda x: x[2], reverse=True)
        
        best_text, best_method, best_score = good_candidates[0]
        
        # Determine info
        is_sinhala = self.has_sinhala_chars(best_text)
        lang_flag = "🇱🇰 Sinhala" if is_sinhala else "🇺🇸 English"
        
        if best_score >= 85:
            quality = "Excellent"
            tag = "excellent"
        elif best_score >= 70:
            quality = "Good"
            tag = "good"
        elif best_score >= 50:
            quality = "Fair"
            tag = "fair"
        else:
            quality = "Poor"
            tag = "poor"
        
        method_display = "Custom Model" if "Custom" in best_method else best_method.replace("Fallback-", "")
        info = f"{lang_flag} ({method_display}, {quality})"
        
        self.add_result(f"\\n📊 Quality Analysis Complete:", "header")
        self.add_result(f"🏆 SELECTED: {info}", tag)
        
        return best_text, info, best_score
    
    def record_audio(self):
        """Record and process audio"""
        if not self.models_loaded or self.is_recording:
            return
        
        self.is_recording = True
        self.record_btn.config(text="🔴 Recording...", state='disabled', bg='#ff8888')
        
        threading.Thread(target=self.record_and_process, daemon=True).start()
    
    def record_and_process(self):
        """Background recording and processing"""
        try:
            self.add_result(f"\\n🔴 Recording {self.record_duration} seconds... speak now!", "header")
            
            # Record
            audio = sd.rec(int(self.record_duration * self.sample_rate), 
                         samplerate=self.sample_rate, channels=1, dtype='float32')
            sd.wait()
            
            audio_flat = audio.flatten()
            level = np.max(np.abs(audio_flat))
            
            self.add_result(f"📊 Audio level: {level:.4f}", "good")
            
            if level < 0.008:
                self.add_result("⚠️ Audio too quiet - try speaking louder!", "fair")
                return
            
            # Normalize
            if level > 0:
                audio_flat = audio_flat / level * 0.85
            
            # Transcribe
            text, info, score = self.fusion_transcribe(audio_flat)
            
            # Display final result
            timestamp = time.strftime("%H:%M:%S")
            self.add_result("\\n" + "=" * 65, "header")
            self.add_result(f"🎤 FINAL RESULT [{timestamp}]: {info}", "excellent")
            final_text = f'"{text}"'
            self.add_result(f"💬 {final_text}", "header")
            self.add_result(f"📊 Quality Score: {score}/100", "good")
            self.add_result("=" * 65, "header")
            
        except Exception as e:
            self.add_result(f"❌ Error during recording: {e}", "poor")
        finally:
            self.root.after(0, self.reset_button)
    
    def reset_button(self):
        """Reset the record button"""
        self.is_recording = False
        self.record_btn.config(text="🔴 Record 3 Seconds", state='normal', bg='#00aa44')
    
    def clear_results(self):
        """Clear the results display"""
        self.results_text.delete(1.0, tk.END)
        self.add_result("🗑️ Results cleared - Ready for new recordings!", "header")
    
    def run(self):
        """Start the GUI application"""
        try:
            self.root.mainloop()
        except KeyboardInterrupt:
            pass

if __name__ == "__main__":
    app = CompleteSinhalaSTTGUI()
    app.run()