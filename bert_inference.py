#!/usr/bin/env python3
"""
Medical BERT Inference - Load và sử dụng trained BERT model
"""

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel
import numpy as np
import os
import json
from datetime import datetime

class MedicalBERTClassifier(nn.Module):
    """BERT-based Medical Intent Classifier - Copy của training class"""
    
    def __init__(self, model_name, num_classes, dropout=0.3):
        super(MedicalBERTClassifier, self).__init__()
        
        self.bert = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_classes)
    
    def forward(self, input_ids, attention_mask):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        pooled_output = outputs.pooler_output
        output = self.dropout(pooled_output)
        return self.classifier(output)

class MedicalBERTInference:
    """Inference engine cho Medical BERT model"""
    
    def __init__(self, model_path="models/medical_bert_best.pth"):
        """
        Initialize inference engine
        
        Args:
            model_path: Path to trained model
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.tokenizer = None
        self.label_encoder = None
        self.max_length = 128
        self.class_names = []
        
        # Emergency keywords để priority detection
        self.emergency_keywords = [
            'cấp cứu', 'emergency', 'nguy hiểm', 'nguy kịch',
            'đau ngực dữ dội', 'khó thở', 'mất ý thức', 
            'xuất huyết', 'chảy máu nhiều', 'sốt cao',
            'co giật', 'đột quỵ', 'tim đập nhanh',
            'hôn mê', 'ngộ độc', 'dị ứng nặng', 'help', 'sos'
        ]
        
        if os.path.exists(model_path):
            self.load_model(model_path)
            print(f"✅ Model loaded successfully!")
        else:
            print(f"⚠️ Model file not found: {model_path}")
    
    def load_model(self, model_path):
        """Load trained BERT model"""
        print(f"📂 Loading model from {model_path}...")
        
        # Load model data
        model_data = torch.load(model_path, map_location=self.device)
        
        # Initialize tokenizer
        model_name = model_data.get('model_name', 'vinai/phobert-base')
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Add special tokens (same as training)
        special_tokens = ['[SYMPTOM]', '[DRUG]', '[EMERGENCY]']
        self.tokenizer.add_tokens(special_tokens)
        
        # Initialize model
        num_classes = model_data['num_classes']
        self.model = MedicalBERTClassifier(
            model_name=model_name,
            num_classes=num_classes,
            dropout=0.3
        )
        
        # Resize embeddings
        self.model.bert.resize_token_embeddings(len(self.tokenizer))
        
        # Load state dict
        self.model.load_state_dict(model_data['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        # Load other components
        self.label_encoder = model_data['label_encoder']
        self.max_length = model_data.get('max_length', 128)
        self.class_names = model_data.get('class_names', [])
        
        print(f"🎯 Classes: {self.class_names}")
        print(f"📏 Max length: {self.max_length}")
    
    def preprocess_text(self, text):
        """Preprocess input text"""
        if not isinstance(text, str):
            return ""
        
        text = text.strip()
        return text
    
    def detect_emergency(self, text):
        """Quick emergency detection"""
        text_lower = text.lower()
        
        for keyword in self.emergency_keywords:
            if keyword in text_lower:
                return True
        
        return False
    
    def predict(self, text, return_probabilities=False):
        """
        Predict intent for input text
        
        Args:
            text: Input text
            return_probabilities: Return all class probabilities
            
        Returns:
            intent, confidence [, probabilities]
        """
        if self.model is None:
            raise ValueError("Model not loaded!")
        
        # Quick emergency check
        if self.detect_emergency(text):
            if return_probabilities:
                probs = {cls: 0.0 for cls in self.class_names}
                probs['emergency'] = 1.0
                return 'emergency', 1.0, probs
            return 'emergency', 1.0
        
        # Preprocess
        text = self.preprocess_text(text)
        
        if len(text.strip()) < 2:
            if return_probabilities:
                probs = {cls: 0.0 for cls in self.class_names}
                probs['unknown'] = 1.0
                return 'unknown', 1.0, probs
            return 'unknown', 1.0
        
        # Tokenize
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(input_ids, attention_mask)
            probabilities = torch.softmax(outputs, dim=1)
            predicted_class = torch.argmax(probabilities, dim=1)
        
        # Convert to label
        predicted_idx = predicted_class.cpu().numpy()[0]
        predicted_intent = self.label_encoder.inverse_transform([predicted_idx])[0]
        confidence = probabilities.max().item()
        
        # Low confidence threshold
        if confidence < 0.3:
            predicted_intent = 'unknown'
        
        if return_probabilities:
            # Create probability dict
            probs_array = probabilities.cpu().numpy()[0]
            prob_dict = {}
            for idx, prob in enumerate(probs_array):
                class_name = self.label_encoder.inverse_transform([idx])[0]
                prob_dict[class_name] = float(prob)
            
            return predicted_intent, confidence, prob_dict
        
        return predicted_intent, confidence
    
    def batch_predict(self, texts):
        """Predict multiple texts"""
        results = []
        
        for text in texts:
            intent, confidence = self.predict(text)
            results.append({
                'text': text,
                'intent': intent,
                'confidence': confidence
            })
        
        return results
    
    def get_model_info(self):
        """Get model information"""
        if self.model is None:
            return {"status": "Model not loaded"}
        
        return {
            "status": "Model loaded",
            "classes": self.class_names,
            "num_classes": len(self.class_names),
            "max_length": self.max_length,
            "device": str(self.device),
            "model_type": "BERT-based Medical Intent Classifier"
        }

def test_inference():
    """Test inference với examples"""
    print("🧪 Testing Medical BERT Inference")
    print("=" * 50)
    
    # Initialize inference
    inference = MedicalBERTInference()
    
    if inference.model is None:
        print("❌ No trained model found. Please train model first!")
        return
    
    # Test cases
    test_cases = [
        # Symptom inquiry
        "Tôi bị đau đầu dữ dội từ sáng",
        "Em bé bị sốt cao mấy ngày nay",
        "Cảm thấy chóng mặt khi đứng dậy",
        
        # Drug questions  
        "Paracetamol có tác dụng gì?",
        "Thuốc amoxicillin dùng để chữa bệnh gì?",
        "Thông tin về thuốc aspirin",
        
        # Emergency
        "Cấp cứu! Tôi bị đau ngực nghiêm trọng",
        "Help! Không thể thở được",
        "Emergency! Bé bị co giật",
        
        # Side effects
        "Thuốc này có tác dụng phụ gì không?",
        "Uống paracetamol có hại gì không?",
        "Thuốc có an toàn cho bà bầu không?",
        
        # Dosage
        "Uống thuốc này bao nhiêu viên một lần?",
        "Liều lượng aspirin như thế nào?",
        "Một ngày uống mấy lần?",
        
        # General health
        "Làm sao để tăng sức đề kháng?",
        "Chế độ ăn uống lành mạnh như thế nào?",
        "Cách giữ gìn sức khỏe?",
        
        # Greeting
        "Xin chào bác sĩ",
        "Hello",
        "Chào buổi sáng",
        
        # Unknown
        "Thời tiết hôm nay thế nào?",
        "Bóng đá Việt Nam có hay không?",
        "abcdef xyz 123"
    ]
    
    print(f"📊 Testing {len(test_cases)} examples:\n")
    
    # Test each case
    correct_predictions = 0
    total_predictions = len(test_cases)
    
    for i, text in enumerate(test_cases, 1):
        intent, confidence, probabilities = inference.predict(text, return_probabilities=True)
        
        print(f"{i:2d}. Text: '{text}'")
        print(f"    Intent: {intent}")
        print(f"    Confidence: {confidence:.3f}")
        
        # Show top 3 probabilities
        top_3 = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)[:3]
        print(f"    Top 3: {', '.join([f'{k}:{v:.3f}' for k, v in top_3])}")
        print()
    
    # Model info
    info = inference.get_model_info()
    print(f"📋 Model Info:")
    for key, value in info.items():
        print(f"  {key}: {value}")

def interactive_test():
    """Interactive testing"""
    print("🤖 Interactive Medical BERT Testing")
    print("=" * 40)
    print("Type 'quit' to exit\n")
    
    # Initialize
    inference = MedicalBERTInference()
    
    if inference.model is None:
        print("❌ No trained model found!")
        return
    
    while True:
        try:
            text = input("Enter medical query: ").strip()
            
            if text.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break
            
            if not text:
                continue
            
            # Predict
            intent, confidence, probabilities = inference.predict(text, return_probabilities=True)
            
            print(f"🎯 Intent: {intent}")
            print(f"📊 Confidence: {confidence:.3f}")
            
            # Show all probabilities
            print("📈 All probabilities:")
            sorted_probs = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)
            for intent_name, prob in sorted_probs:
                bar = "█" * int(prob * 20)  # Visual bar
                print(f"  {intent_name:15s}: {prob:.3f} {bar}")
            
            print("-" * 40)
            
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Medical BERT Inference')
    parser.add_argument('--test', action='store_true', help='Run test examples')
    parser.add_argument('--interactive', action='store_true', help='Interactive testing')
    parser.add_argument('--model', type=str, default='models/medical_bert_best.pth', 
                       help='Path to model file')
    
    args = parser.parse_args()
    
    if args.interactive:
        interactive_test()
    elif args.test:
        test_inference()
    else:
        # Default: run both
        test_inference()
        print("\n" + "="*50 + "\n")
        interactive_test()