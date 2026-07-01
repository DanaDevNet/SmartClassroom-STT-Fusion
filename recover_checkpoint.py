#!/usr/bin/env python3
"""
Checkpoint Recovery for Sinhala STT Model
Helps reconstruct or locate the missing pytorch_model.bin
"""

import os
import torch
import json
from pathlib import Path
import shutil

class CheckpointRecovery:
    def __init__(self):
        self.checkpoint_dir = "/Users/dananjayaariyasena/Desktop/SInhala STT checkpoint-500"
        
    def analyze_checkpoint(self):
        """Analyze what files we have and what's missing"""
        print("🔍 Analyzing Checkpoint Files...")
        print("="*50)
        
        required_files = {
            "config.json": "Model configuration",
            "generation_config.json": "Generation settings", 
            "pytorch_model.bin": "Main model weights (MISSING - CRITICAL)",
            "tokenizer.json": "Tokenizer (optional)",
            "preprocessor_config.json": "Audio processor config (optional)"
        }
        
        training_files = {
            "optimizer.pt": "Optimizer state (1.8GB)",
            "scheduler.pt": "Learning rate scheduler",
            "trainer_state.json": "Training progress info",
            "training_args.bin": "Training arguments",
            "rng_state.pth": "Random number generator state"
        }
        
        print("📋 Required Model Files:")
        for filename, description in required_files.items():
            filepath = os.path.join(self.checkpoint_dir, filename)
            if os.path.exists(filepath):
                size = os.path.getsize(filepath)
                print(f"   ✅ {filename} - {description} ({size:,} bytes)")
            else:
                print(f"   ❌ {filename} - {description}")
        
        print("\\n📋 Training Checkpoint Files:")
        for filename, description in training_files.items():
            filepath = os.path.join(self.checkpoint_dir, filename)
            if os.path.exists(filepath):
                size = os.path.getsize(filepath)
                size_mb = size / (1024 * 1024)
                print(f"   ✅ {filename} - {description} ({size_mb:.1f} MB)")
            else:
                print(f"   ❌ {filename} - {description}")
    
    def check_training_info(self):
        """Read training information to understand the model"""
        print("\\n🎯 Training Information:")
        print("-" * 30)
        
        try:
            trainer_state_path = os.path.join(self.checkpoint_dir, "trainer_state.json")
            if os.path.exists(trainer_state_path):
                with open(trainer_state_path, 'r') as f:
                    state = json.load(f)
                
                print(f"   📊 Training Step: {state.get('global_step', 'Unknown')}")
                print(f"   📈 Epoch: {state.get('epoch', 'Unknown'):.2f}")
                print(f"   🏆 Best Checkpoint: {state.get('best_model_checkpoint', 'None')}")
                
                if 'log_history' in state and state['log_history']:
                    last_log = state['log_history'][-1]
                    if 'eval_loss' in last_log:
                        print(f"   📉 Final Loss: {last_log['eval_loss']:.4f}")
            
            # Check config for model details
            config_path = os.path.join(self.checkpoint_dir, "config.json")
            if os.path.exists(config_path):
                with open(config_path, 'r') as f:
                    config = json.load(f)
                
                print(f"   🤖 Model Type: {config.get('model_type', 'Unknown')}")
                print(f"   🧠 Architecture: {config.get('architectures', ['Unknown'])[0]}")
                print(f"   📐 Model Size: {config.get('d_model', 'Unknown')} dimensions")
                
        except Exception as e:
            print(f"   ❌ Error reading training info: {e}")
    
    def suggest_recovery_options(self):
        """Suggest ways to recover the missing model"""
        print("\\n🛠️ Recovery Options:")
        print("=" * 30)
        
        print("\\n1️⃣ **LOCATE ORIGINAL MODEL** (Recommended)")
        print("   Your training was done at: '/content/drive/MyDrive/my_upgraded_sinhala_STT/checkpoint-500'")
        print("   👉 Check your Google Drive for this folder")
        print("   👉 Look for 'pytorch_model.bin' (usually 250MB-2GB)")
        print("   👉 Download and copy it to this directory")
        
        print("\\n2️⃣ **CHECK GOOGLE COLAB OUTPUTS**") 
        print("   👉 Go to your Colab notebook where you trained")
        print("   👉 Check the 'Files' panel for downloaded models")
        print("   👉 Re-run the save/download cells")
        
        print("\\n3️⃣ **SEARCH LOCAL DOWNLOADS**")
        print("   👉 Check your Downloads folder")
        print("   👉 Look for files named 'pytorch_model.bin' or similar")
        print("   👉 Check dates around your training time")
        
        print("\\n4️⃣ **RECONSTRUCT FROM OPTIMIZER** (Advanced)")
        print("   👉 The optimizer.pt file (1.8GB) contains some model state")
        print("   👉 This is complex and may not work perfectly")
        print("   👉 Better to find the original model if possible")
        
        print("\\n5️⃣ **USE FALLBACK MODELS** (Temporary)")
        print("   👉 Use base Whisper while searching for your model")
        print("   👉 The fusion system supports fallback modes")
    
    def try_create_minimal_model(self):
        """Attempt to create a minimal working model for testing"""
        print("\\n🔨 Creating Minimal Test Model...")
        print("-" * 35)
        
        try:
            from transformers import WhisperForConditionalGeneration, WhisperProcessor
            
            # Load base Whisper small
            print("   📥 Loading base Whisper-small...")
            base_model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")
            base_processor = WhisperProcessor.from_pretrained("openai/whisper-small")
            
            # Create a test directory
            test_dir = os.path.join(self.checkpoint_dir, "test_model")
            os.makedirs(test_dir, exist_ok=True)
            
            # Save the base model as a test
            print("   💾 Saving test model...")
            base_model.save_pretrained(test_dir)
            base_processor.save_pretrained(test_dir)
            
            # Copy your config if it exists
            config_src = os.path.join(self.checkpoint_dir, "config.json")
            config_dst = os.path.join(test_dir, "config.json")
            if os.path.exists(config_src):
                shutil.copy2(config_src, config_dst)
                print("   📋 Copied your config file")
            
            print(f"   ✅ Test model created at: {test_dir}")
            print("   ⚠️ This is NOT your trained model - just for testing!")
            
            return test_dir
            
        except Exception as e:
            print(f"   ❌ Failed to create test model: {e}")
            return None
    
    def run_recovery(self):
        """Main recovery process"""
        print("🔧 Sinhala STT Model Recovery")
        print("="*40)
        
        self.analyze_checkpoint()
        self.check_training_info()
        self.suggest_recovery_options()
        
        print("\\n" + "="*60)
        print("💡 **IMMEDIATE ACTION PLAN:**")
        print("1. Check your Google Drive for the original model")
        print("2. Look in: MyDrive/my_upgraded_sinhala_STT/checkpoint-500/")
        print("3. Download 'pytorch_model.bin' if found")
        print("4. Copy it to this directory")
        print("5. Run the fusion system again")
        print("="*60)
        
        # Ask if user wants to create test model
        try:
            response = input("\\n❓ Create minimal test model for testing? (y/n): ").strip().lower()
            if response in ['y', 'yes']:
                test_dir = self.try_create_minimal_model()
                if test_dir:
                    print("\\n🎯 You can now test with:")
                    print(f"   python3 -c \"from advanced_sinhala_fusion import *; f = AdvancedSinhalaSTTFusion(); f.checkpoint_dir = '{test_dir}'; f.run_interactive()\"")
        except KeyboardInterrupt:
            print("\\n👋 Recovery session ended")

if __name__ == "__main__":
    recovery = CheckpointRecovery()
    recovery.run_recovery()