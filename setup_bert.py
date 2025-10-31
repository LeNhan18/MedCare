#!/usr/bin/env python3
"""
Setup script cho Medical BERT Training Environment
"""

import os
import subprocess
import sys
from pathlib import Path

def check_python_version():
    """Check Python version"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8+ required!")
        return False
    
    print(f"✅ Python {version.major}.{version.minor}.{version.micro}")
    return True

def install_requirements():
    """Install required packages"""
    print("📦 Installing requirements...")
    
    try:
        # Install basic requirements first
        basic_packages = [
            "torch>=1.13.0",
            "transformers>=4.20.0", 
            "pandas>=1.5.0",
            "numpy>=1.21.0",
            "scikit-learn>=1.1.0",
            "matplotlib>=3.5.0",
            "seaborn>=0.11.0",
            "tqdm>=4.64.0"
        ]
        
        for package in basic_packages:
            print(f"  Installing {package}...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        
        print("✅ Basic packages installed!")
        
        # Try Vietnamese NLP packages
        vn_packages = ["underthesea", "pyvi"]
        for package in vn_packages:
            try:
                print(f"  Installing {package}...")
                subprocess.check_call([sys.executable, "-m", "pip", "install", package])
            except subprocess.CalledProcessError:
                print(f"⚠️ Failed to install {package} - not critical")
        
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install packages: {e}")
        return False

def create_directories():
    """Create necessary directories"""
    print("📁 Creating directories...")
    
    dirs = [
        "models",
        "plots", 
        "data",
        "logs",
        "checkpoints"
    ]
    
    for dir_name in dirs:
        Path(dir_name).mkdir(exist_ok=True)
        print(f"  ✅ {dir_name}/")
    
    return True

def check_gpu():
    """Check GPU availability"""
    print("🔍 Checking GPU availability...")
    
    try:
        import torch
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            gpu_name = torch.cuda.get_device_name(0)
            print(f"✅ GPU available: {gpu_name} (x{gpu_count})")
            print(f"   CUDA Version: {torch.version.cuda}")
            return True
        else:
            print("⚠️ No GPU detected - will use CPU (slower)")
            return False
    except ImportError:
        print("⚠️ PyTorch not installed yet")
        return False

def download_phobert_model():
    """Pre-download PhoBERT model"""
    print("📥 Pre-downloading PhoBERT model...")
    
    try:
        from transformers import AutoTokenizer, AutoModel
        
        model_name = "vinai/phobert-base"
        print(f"  Downloading {model_name}...")
        
        # Download tokenizer and model
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name)
        
        print("✅ PhoBERT model downloaded successfully!")
        return True
        
    except Exception as e:
        print(f"⚠️ Failed to download PhoBERT: {e}")
        print("   Model will be downloaded during training")
        return False

def verify_installation():
    """Verify installation"""
    print("🧪 Verifying installation...")
    
    required_packages = [
        "torch",
        "transformers", 
        "pandas",
        "numpy",
        "sklearn",
        "matplotlib",
        "seaborn",
        "tqdm"
    ]
    
    missing = []
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"  ✅ {package}")
        except ImportError:
            missing.append(package)
            print(f"  ❌ {package}")
    
    if missing:
        print(f"\n❌ Missing packages: {missing}")
        return False
    
    print("\n✅ All required packages installed!")
    return True

def create_sample_config():
    """Create sample training config"""
    config = {
        "model_name": "vinai/phobert-base",
        "max_length": 128,
        "batch_size": 16,
        "epochs": 10,
        "learning_rate": 2e-5,
        "dropout": 0.3,
        "warmup_ratio": 0.1,
        "weight_decay": 0.01,
        "patience": 3,
        "test_size": 0.2,
        "val_size": 0.1
    }
    
    import json
    with open("config_bert.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    
    print("✅ Sample config created: config_bert.json")

def main():
    """Main setup function"""
    print("🏥 Medical BERT Setup")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        return False
    
    # Create directories
    if not create_directories():
        return False
    
    # Install requirements
    if not install_requirements():
        return False
    
    # Check GPU
    check_gpu()
    
    # Verify installation
    if not verify_installation():
        return False
    
    # Download model
    download_phobert_model()
    
    # Create config
    create_sample_config()
    
    print("\n🎉 Setup completed successfully!")
    print("\nNext steps:")
    print("1. Prepare your dataset in data/ folder")
    print("2. Run: python train_medical_bert.py")
    print("3. Test with: python bert_inference.py --test")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)