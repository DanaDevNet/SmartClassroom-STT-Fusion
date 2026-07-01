#!/usr/bin/env python3
"""
Sinhala Model Locator - Find Your Trained Model
Searches common locations for your missing pytorch_model.bin
"""

import os
import glob
import json
from pathlib import Path
from datetime import datetime

class SinhalaModelLocator:
    def __init__(self):
        self.home_dir = Path.home()
        self.search_patterns = [
            "**/pytorch_model.bin",
            "**/model.safetensors", 
            "**/whisper*sinhala*.bin",
            "**/sinhala*.bin",
            "**/*stt*.bin",
            "**/checkpoint-500/**/*.bin"
        ]
        
    def search_system_wide(self):
        """Search for model files across common locations"""
        print("🔍 Searching for Sinhala STT Model Files...")
        print("="*50)
        
        search_locations = [
            str(self.home_dir / "Desktop"),
            str(self.home_dir / "Downloads"), 
            str(self.home_dir / "Documents"),
            "/Users/dananjayaariyasena/Desktop",  # Your desktop
            "/content/drive/MyDrive",  # Google Colab default (if mounted)
        ]
        
        found_files = []
        
        for location in search_locations:
            if not os.path.exists(location):
                continue
                
            print(f"\\n📁 Searching in: {location}")
            
            for pattern in self.search_patterns:
                try:
                    search_path = os.path.join(location, pattern)
                    matches = glob.glob(search_path, recursive=True)
                    
                    for match in matches:
                        if os.path.isfile(match):
                            size = os.path.getsize(match)
                            if size > 50 * 1024 * 1024:  # >50MB (likely a model)
                                found_files.append({
                                    'path': match,
                                    'size_mb': size / (1024 * 1024),
                                    'modified': datetime.fromtimestamp(os.path.getmtime(match))
                                })
                                print(f"   ✅ {os.path.basename(match)} ({size / (1024*1024):.1f} MB)")
                                
                except Exception as e:
                    print(f"   ❌ Error searching {pattern}: {e}")
        
        return found_files
    
    def check_google_drive_hints(self):
        """Look for signs of Google Drive """
        print("\\n🔍 Checking for Google Drive traces...")
        
        # Common Google Drive locations on macOS
        gdrive_locations = [
            str(self.home_dir / "Google Drive"),
            str(self.home_dir / "GoogleDrive"), 
            "/Volumes/GoogleDrive",
            str(self.home_dir / "Library/CloudStorage/GoogleDrive-*")
        ]
        
        for location in gdrive_locations:
            if "*" in location:
                matches = glob.glob(location)
                for match in matches:
                    if os.path.exists(match):
                        print(f"   🌤️ Found Google Drive: {match}")
                        self.search_in_directory(match)
            else:
                if os.path.exists(location):
                    print(f"   🌤️ Found Google Drive: {location}")
                    self.search_in_directory(location)
    
    def search_in_directory(self, directory):
        """Deep search in a specific directory"""
        print(f"      🔍 Searching in: {directory}")
        
        for pattern in self.search_patterns:
            try:
                search_path = os.path.join(directory, pattern)
                matches = glob.glob(search_path, recursive=True) 
                
                for match in matches:
                    if os.path.isfile(match):
                        size = os.path.getsize(match)
                        if size > 50 * 1024 * 1024:  # >50MB
                            print(f"         ✅ {match} ({size / (1024*1024):.1f} MB)")
                            
            except Exception as e:
                print(f"         ❌ Error: {e}")
    
    def check_browser_downloads(self):
        """Check browser download directories"""
        print("\\n🌐 Checking browser downloads...")
        
        download_paths = [
            str(self.home_dir / "Downloads"),
            str(self.home_dir / "Library/Application Support/Google/Chrome/Default/Downloads"),
            str(self.home_dir / "Library/Application Support/Firefox/Profiles/*/downloads.sqlite")
        ]
        
        for path in download_paths:
            if os.path.exists(path):
                print(f"   📥 Checking: {path}")
                
                # Look for model files in downloads
                if os.path.isdir(path):
                    for pattern in ["*.bin", "*.pt", "*.pth", "*model*", "*checkpoint*"]:
                        matches = glob.glob(os.path.join(path, pattern))
                        for match in matches:
                            size = os.path.getsize(match) 
                            if size > 10 * 1024 * 1024:  # >10MB
                                print(f"      📦 {os.path.basename(match)} ({size / (1024*1024):.1f} MB)")
    
    def analyze_checkpoint_metadata(self):
        """Analyze your checkpoint directory for clues"""
        print("\\n🕵️ Analyzing checkpoint metadata...")
        
        checkpoint_dir = "/Users/dananjayaariyasena/Desktop/SInhala STT checkpoint-500"
        
        if not os.path.exists(checkpoint_dir):
            print("   ❌ Checkpoint directory not found")
            return
        
        # Read training state
        trainer_state_path = os.path.join(checkpoint_dir, "trainer_state.json")
        if os.path.exists(trainer_state_path):
            try:
                with open(trainer_state_path, 'r') as f:
                    state = json.load(f)
                
                print(f"   📊 Training completed: Step {state.get('global_step', 'Unknown')}")
                print(f"   🏆 Best checkpoint: {state.get('best_model_checkpoint', 'None')}")
                
                # Extract the original path
                best_checkpoint = state.get('best_model_checkpoint', '')
                if best_checkpoint:
                    print(f"\\n💡 ORIGINAL LOCATION:")
                    print(f"   {best_checkpoint}")
                    print(f"   👆 This is where your model should be!")
                    
                    # Suggest where to look
                    if '/content/drive/MyDrive' in best_checkpoint:
                        print("\\n📋 ACTION PLAN:")
                        print("   1. Check your Google Drive")
                        print("   2. Look for folder: my_upgraded_sinhala_STT")
                        print("   3. Go to: checkpoint-500 subfolder")
                        print("   4. Download: pytorch_model.bin")
                        print("   5. Copy to your checkpoint directory")
                
            except Exception as e:
                print(f"   ❌ Error reading trainer state: {e}")
    
    def suggest_recovery_actions(self, found_files):
        """Provide specific recovery suggestions"""
        print("\\n🛠️ RECOVERY ACTION PLAN:")
        print("="*40)
        
        if found_files:
            print(f"\\n✅ Found {len(found_files)} potential model file(s):")
            
            # Sort by size (largest first)
            found_files.sort(key=lambda x: x['size_mb'], reverse=True)
            
            for i, file_info in enumerate(found_files, 1):
                print(f"\\n{i}. {file_info['path']}")
                print(f"   Size: {file_info['size_mb']:.1f} MB")
                print(f"   Modified: {file_info['modified'].strftime('%Y-%m-%d %H:%M')}")
                
                # Copy command
                target = "/Users/dananjayaariyasena/Desktop/SInhala STT checkpoint-500/pytorch_model.bin"
                print(f"   \\n   📋 To test this file:")
                print(f"   cp \"{file_info['path']}\" \"{target}\"")
            
            print(f"\\n💡 TRY THE LARGEST FILE FIRST (usually the trained model)")
            
        else:
            print("\\n❌ No model files found in common locations")
            print("\\n🔍 MANUAL SEARCH STEPS:")
            print("1. Open Finder")
            print("2. Search for 'pytorch_model.bin'")
            print("3. Look for files >200MB created recently")
            print("4. Check your Google Drive web interface")
            print("5. Look in Colab notebook outputs")
        
        print("\\n🎯 NEXT STEPS:")
        print("1. Locate and copy pytorch_model.bin")
        print("2. Place it in the checkpoint directory") 
        print("3. Run the fusion system again")
        print("4. Your trained model will load automatically!")
    
    def run_search(self):
        """Main search process"""
        print("🎯 Sinhala Model Locator")
        print("Searching for your trained model...")
        print("="*50)
        
        # Search for model files
        found_files = self.search_system_wide()
        
        # Check Google Drive
        self.check_google_drive_hints()
        
        # Check downloads
        self.check_browser_downloads()
        
        # Analyze metadata
        self.analyze_checkpoint_metadata()
        
        # Provide recovery suggestions
        self.suggest_recovery_actions(found_files)

if __name__ == "__main__":
    locator = SinhalaModelLocator()
    locator.run_search()