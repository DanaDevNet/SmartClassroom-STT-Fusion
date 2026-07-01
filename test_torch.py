# test_torch.py - improved debug version

print("Script started! Hello from test_torch.py")

try:
    import torch
    print("Successfully imported torch!")
    print("PyTorch version:", torch.__version__)
    
    print("Is MPS built into this PyTorch?", torch.backends.mps.is_built())
    print("Is MPS available right now?", torch.backends.mps.is_available())
    
    if torch.backends.mps.is_available():
        print("✅ Great! Your Mac can use GPU (MPS) acceleration.")
        print("You can now set device = 'mps' in Whisper code for faster speed.")
    else:
        print("❌ MPS not available at the moment.")
        print("   → It will still run on CPU (slower but works).")
        print("   → Common reasons: macOS version too old, Python not native arm64, or PyTorch install issue.")

except ImportError as e:
    print("ERROR: Cannot import torch →", e)
    print("   → Did the pip install torch torchaudio finish without errors?")
except Exception as e:
    print("Unexpected error:", e)

print("Script finished.")