#!/usr/bin/env python3
"""
Fixed STT GUI - No More Sinhala Garbage!
Easy-to-use window with Start/Stop buttons
"""

import torch
import numpy as np
import sounddevice as sd
import tkinter as tk
from tkinter import scrolledtext, messagebox
import threading
import queue
import time
from transformers import pipeline
import warnings
warnings.filterwarnings("ignore")

class SmartSTTGUI:
    def __init__(self):
        # Audio settings
        self.SAMPLE_RATE = 16000
        self.RECORD_SECONDS = 3
        self.MODEL_NAME = "openai/whisper-small"
        
        # State
        self.pipe = None
        self.is_recording = False
        self.audio_queue = queue.Queue()
        
        # Create GUI
        self.setup_gui()
        
    def setup_gui(self):
        """Create the user interface"""
        self.root = tk.Tk()
        self.root.title("🎯 Fixed STT - No More Sinhala Garbage!")
        self.root.geometry("700x500")
        self.root.configure(bg='#2b2b2b')
        
        # Title
        title = tk.Label(self.root, text="🎤 Smart Speech-to-Text", 
                        font=('Arial', 18, 'bold'), bg='#2b2b2b', fg='white')
        title.pack(pady=10)
        
        # Status label
        self.status_label = tk.Label(self.root, text="Loading model...", 
                                   font=('Arial', 12), bg='#2b2b2b', fg='yellow')
        self.status_label.pack(pady=5)
        
        # Control frame
        control_frame = tk.Frame(self.root, bg='#2b2b2b')
        control_frame.pack(pady=10)
        
        # Record button
        self.record_btn = tk.Button(control_frame, text="🔴 Record 3 Seconds", 
                                  font=('Arial', 14, 'bold'), width=20, height=2,
                                  bg='#ff4444', fg='white', state='disabled',
                                  command=self.record_audio)
        self.record_btn.pack(side=tk.LEFT, padx=10)
        
        # Clear button
        clear_btn = tk.Button(control_frame, text="🗑️ Clear", 
                            font=('Arial', 12), width=10, height=2,
                            bg='#666666', fg='white', command=self.clear_text)
        clear_btn.pack(side=tk.LEFT, padx=10)
        
        # Info label
        info_label = tk.Label(self.root, 
                            text="💡 Quality filtering prevents Sinhala repetition garbage!",
                            font=('Arial', 10), bg='#2b2b2b', fg='#cccccc')
        info_label.pack(pady=(10, 5))
        
        # Results area
        result_frame = tk.Frame(self.root, bg='#2b2b2b')
        result_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        
        tk.Label(result_frame, text="📝 Transcription Results:", 
                font=('Arial', 12, 'bold'), bg='#2b2b2b', fg='white').pack(anchor='w')
        
        self.text_area = scrolledtext.ScrolledText(result_frame, 
                                                 font=('Arial', 11), 
                                                 height=15, 
                                                 bg='#1e1e1e', fg='white',
                                                 insertbackground='white')
        self.text_area.pack(fill=tk.BOTH, expand=True)
        
        # Load model in background
        threading.Thread(target=self.load_model_async, daemon=True).start()
        
    def load_model_async(self):
        """Load the Whisper model in background"""
        try:
            self.status_label.config(text="🚀 Loading Whisper model...", fg='yellow')
            
            device = 0 if torch.cuda.is_available() else "cpu"
            torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            
            self.pipe = pipeline("automatic-speech-recognition", 
                               model=self.MODEL_NAME, 
                               torch_dtype=torch_dtype, 
                               device=device)
            
            # Enable the record button
            self.record_btn.config(state='normal', bg='#44ff44')
            self.status_label.config(text="✅ Ready! Click Record to start", fg='#44ff44')
            
        except Exception as e:
            self.status_label.config(text=f"❌ Error loading model: {e}", fg='red')
            messagebox.showerror("Error", f"Failed to load model:\\n{e}")
    
    def is_garbage(self, text):
        """Detect repetitive garbage text"""
        if not text or len(text.strip()) < 2:
            return True
            
        clean = text.replace(' ', '').replace('.', '').replace(',', '')
        if len(clean) < 3:
            return False
            
        # Character repetition check
        char_counts = {}
        for char in clean:
            char_counts[char] = char_counts.get(char, 0) + 1
        
        if char_counts:
            max_count = max(char_counts.values())
            repetition_ratio = max_count / len(clean) 
            if repetition_ratio > 0.4:
                return True
        
        # Word repetition check
        words = text.split()
        if len(words) >= 3:
            unique_ratio = len(set(words)) / len(words)
            if unique_ratio < 0.5:
                return True
                
        return False
    
    def has_sinhala(self, text):
        """Check for Sinhala characters"""
        return any(0x0D80 <= ord(char) <= 0x0DFF for char in text)
    
    def score_quality(self, text):
        """Rate transcription quality 0-100"""
        if self.is_garbage(text):
            return 0
            
        score = 50
        words = text.split()
        
        # Length scoring
        if 2 <= len(words) <= 8:
            score += 30
        elif len(words) == 1 and 2 <= len(text) <= 15:
            score += 20
            
        # Diversity bonus
        if len(words) >= 2:
            unique_ratio = len(set(words)) / len(words)
            score += int(unique_ratio * 20)
            
        return min(score, 100)
    
    def transcribe_best_quality(self, audio):
        """Transcribe with quality filtering"""
        results = []
        
        # Try auto-detect
        try:
            result1 = self.pipe(audio, generate_kwargs={"task": "transcribe"})
            text1 = result1["text"].strip()
            score1 = self.score_quality(text1)
            is_sinhala1 = self.has_sinhala(text1)
            results.append((text1, "Auto", score1, is_sinhala1))
        except:
            pass
        
        # Try English
        try:
            result2 = self.pipe(audio, generate_kwargs={"language": "en", "task": "transcribe"})  
            text2 = result2["text"].strip()
            score2 = self.score_quality(text2)
            results.append((text2, "English", score2, False))
        except:
            pass
        
        # Find best result
        if not results:
            return "No speech detected", "Failed", 0
            
        good_results = [(text, method, score, is_si) for text, method, score, is_si in results if score > 0]
        
        if not good_results:
            # All garbage - return with warning
            if results:
                text, method, score, is_si = results[0]
                lang = "Sinhala" if is_si else "English"
                return text, f"{lang} (Poor Quality)", score
            return "No speech", "Failed", 0
        
        # Best quality result
        good_results.sort(key=lambda x: x[2], reverse=True)
        text, method, score, is_sinhala = good_results[0]
        
        lang = "Sinhala 🇱🇰" if is_sinhala else "English 🇺🇸"
        quality = "Excellent" if score >= 80 else "Good" if score >= 60 else "Fair"
        
        return text, f"{lang} ({quality})", score
    
    def record_audio(self):
        """Record and process audio"""
        if not self.pipe:
            messagebox.showwarning("Warning", "Model not loaded yet!")
            return
            
        if self.is_recording:
            return
            
        self.is_recording = True
        self.record_btn.config(text="🔴 Recording...", state='disabled', bg='#ff8888')
        self.status_label.config(text="🔴 Recording 3 seconds - speak now!", fg='red')
        
        # Record in background thread
        threading.Thread(target=self.record_and_process, daemon=True).start()
    
    def record_and_process(self):
        """Record audio and process it"""
        try:
            # Record
            audio = sd.rec(int(self.RECORD_SECONDS * self.SAMPLE_RATE), 
                         samplerate=self.SAMPLE_RATE, channels=1, dtype='float32')
            sd.wait()
            
            # Check audio level
            audio_flat = audio.flatten()
            level = np.max(np.abs(audio_flat))
            
            # Update GUI from main thread
            self.root.after(0, self.update_status, f"📊 Processing... (Level: {level:.3f})", 'yellow')
            
            if level < 0.01:
                self.root.after(0, self.show_result, "⚠️ Audio too quiet - try speaking louder!", "Warning", 0)
                return
            
            # Normalize
            if level > 0:
                audio_flat = audio_flat / level * 0.8
            
            # Transcribe 
            text, info, score = self.transcribe_best_quality(audio_flat)
            
            # Show result
            self.root.after(0, self.show_result, text, info, score)
            
        except Exception as e:
            self.root.after(0, self.show_result, f"Error: {e}", "Failed", 0)
        finally:
            # Reset button
            self.root.after(0, self.reset_button)
    
    def update_status(self, message, color):
        """Update status label"""
        self.status_label.config(text=message, fg=color)
    
    def show_result(self, text, info, score):
        """Display transcription result"""
        timestamp = time.strftime("%H:%M:%S")
        
        # Color based on quality
        if score >= 70:
            color_tag = "good"
        elif score >= 40:
            color_tag = "fair" 
        else:
            color_tag = "poor"
        
        # Add to text area
        result_text = f"\\n[{timestamp}] {info}\\n\"{text}\"\\n{'-'*50}"
        
        self.text_area.insert(tk.END, result_text)
        self.text_area.see(tk.END)  # Scroll to bottom
        
        # Configure color tags
        self.text_area.tag_configure("good", foreground="#44ff44")
        self.text_area.tag_configure("fair", foreground="#ffff44") 
        self.text_area.tag_configure("poor", foreground="#ff4444")
        
        self.status_label.config(text=f"✅ Complete! Quality: {score}/100", fg='#44ff44')
    
    def reset_button(self):
        """Reset record button"""
        self.is_recording = False
        self.record_btn.config(text="🔴 Record 3 Seconds", state='normal', bg='#44ff44')
        self.status_label.config(text="✅ Ready! Click Record to start", fg='#44ff44')
    
    def clear_text(self):
        """Clear the text area"""
        self.text_area.delete(1.0, tk.END)
        self.status_label.config(text="🗑️ Cleared! Ready for recording", fg='#44ff44')
    
    def run(self):
        """Start the GUI"""
        try:
            self.root.mainloop()
        except KeyboardInterrupt:
            pass

if __name__ == "__main__":
    app = SmartSTTGUI()
    app.run()