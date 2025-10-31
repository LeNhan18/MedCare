#!/usr/bin/env python3
"""
Medical NER Inference - Load và sử dụng trained NER model
"""

import torch
import torch.nn as nn
import numpy as np
import os
import json
from datetime import datetime
import re

class BiLSTM_CRF_NER(nn.Module):
    """BiLSTM + CRF model for NER - Copy của training class"""
    
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_labels, dropout=0.1):
        super(BiLSTM_CRF_NER, self).__init__()
        
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.vocab_size = vocab_size
        self.num_labels = num_labels
        
        # Embedding layer
        self.word_embeddings = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        # BiLSTM layer
        self.lstm = nn.LSTM(embedding_dim, hidden_dim // 2, 
                           num_layers=2, bidirectional=True, 
                           batch_first=True, dropout=dropout)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Linear layer to map to label space
        self.hidden2label = nn.Linear(hidden_dim, num_labels)
        
        # CRF layer (simplified)
        self.crf = nn.Linear(num_labels, num_labels)
        
    def forward(self, input_ids, attention_mask=None):
        # Embedding
        embeds = self.word_embeddings(input_ids)
        
        # LSTM
        lstm_out, _ = self.lstm(embeds)
        lstm_out = self.dropout(lstm_out)
        
        # Linear projection
        emissions = self.hidden2label(lstm_out)
        
        return emissions

class MedicalNERInference:
    """Inference engine cho Medical NER model"""
    
    def __init__(self, model_path="models/medical_ner_best.pth"):
        """
        Initialize NER inference engine
        
        Args:
            model_path: Path to trained NER model
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.word_to_idx = {}
        self.label_to_idx = {}
        self.idx_to_label = {}
        
        if os.path.exists(model_path):
            self.load_model(model_path)
            print(f"✅ NER Model loaded successfully!")
        else:
            print(f"⚠️ NER Model file not found: {model_path}")
    
    def load_model(self, model_path):
        """Load trained NER model"""
        print(f"📂 Loading NER model from {model_path}...")
        
        # Load model data
        model_data = torch.load(model_path, map_location=self.device)
        
        # Load vocabularies
        self.word_to_idx = model_data['word_to_idx']
        self.label_to_idx = model_data['label_to_idx']
        self.idx_to_label = model_data['idx_to_label']
        
        # Initialize model
        vocab_size = len(self.word_to_idx)
        num_labels = len(self.label_to_idx)
        embedding_dim = model_data.get('embedding_dim', 100)
        hidden_dim = model_data.get('hidden_dim', 128)
        
        self.model = BiLSTM_CRF_NER(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            num_labels=num_labels,
            dropout=0.1
        )
        
        # Load state dict
        self.model.load_state_dict(model_data['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        print(f"🎯 Labels: {list(self.label_to_idx.keys())}")
        print(f"📚 Vocabulary size: {len(self.word_to_idx)}")
    
    def preprocess_text(self, text):
        """Preprocess input text"""
        if not isinstance(text, str):
            return ""
        
        # Clean text
        text = text.strip()
        
        # Simple Vietnamese text processing
        text = re.sub(r'\s+', ' ', text)  # Multiple spaces to single
        
        return text
    
    def predict(self, text, return_confidence=False):
        """
        Predict NER tags for input text
        
        Args:
            text: Input text
            return_confidence: Return confidence scores
            
        Returns:
            List of (token, label) tuples [, confidences]
        """
        if self.model is None:
            raise ValueError("Model not loaded!")
        
        # Preprocess
        text = self.preprocess_text(text)
        
        if len(text.strip()) < 2:
            return []
        
        # Tokenize
        tokens = text.split()
        
        # Convert to indices
        token_ids = [self.word_to_idx.get(token, self.word_to_idx.get('<UNK>', 1)) for token in tokens]
        
        # Prepare input tensors
        input_ids = torch.tensor([token_ids], dtype=torch.long).to(self.device)
        attention_mask = torch.tensor([[1] * len(token_ids)], dtype=torch.long).to(self.device)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(input_ids, attention_mask)
            
            if return_confidence:
                probabilities = torch.softmax(outputs, dim=-1)
                predictions = torch.argmax(outputs, dim=-1)
                confidences = torch.max(probabilities, dim=-1)[0]
            else:
                predictions = torch.argmax(outputs, dim=-1)
        
        # Convert predictions to labels
        pred_labels = []
        confidences_list = []
        
        for i, pred_idx in enumerate(predictions[0]):
            if i < len(tokens):
                label = self.idx_to_label.get(pred_idx.item(), 'O')
                pred_labels.append(label)
                
                if return_confidence:
                    conf = confidences[0][i].item()
                    confidences_list.append(conf)
        
        # Combine tokens and labels
        results = list(zip(tokens, pred_labels))
        
        if return_confidence:
            return results, confidences_list
        
        return results
    
    def extract_entities(self, text):
        """
        Extract named entities from text
        
        Returns:
            Dictionary with entity types and their spans
        """
        predictions = self.predict(text)
        
        entities = {
            'SYMPTOM': [],
            'DRUG': [],
            'DISEASE': [],
            'BODY_PART': []
        }
        
        current_entity = None
        current_tokens = []
        current_type = None
        
        for token, label in predictions:
            if label.startswith('B-'):
                # Save previous entity
                if current_entity:
                    entity_text = ' '.join(current_tokens)
                    if current_type in entities:
                        entities[current_type].append(entity_text)
                
                # Start new entity
                current_type = label[2:]  # Remove 'B-' prefix
                current_tokens = [token]
                current_entity = True
                
            elif label.startswith('I-') and current_entity:
                # Continue current entity
                current_tokens.append(token)
                
            else:
                # End current entity
                if current_entity:
                    entity_text = ' '.join(current_tokens)
                    if current_type in entities:
                        entities[current_type].append(entity_text)
                    current_entity = None
                    current_tokens = []
                    current_type = None
        
        # Don't forget the last entity
        if current_entity and current_type in entities:
            entity_text = ' '.join(current_tokens)
            entities[current_type].append(entity_text)
        
        # Remove empty lists and duplicates
        cleaned_entities = {}
        for entity_type, entity_list in entities.items():
            if entity_list:
                cleaned_entities[entity_type] = list(set(entity_list))
        
        return cleaned_entities
    
    def get_model_info(self):
        """Get NER model information"""
        if self.model is None:
            return {"status": "Model not loaded"}
        
        return {
            "status": "Model loaded",
            "labels": list(self.label_to_idx.keys()),
            "num_labels": len(self.label_to_idx),
            "vocabulary_size": len(self.word_to_idx),
            "device": str(self.device),
            "model_type": "BiLSTM-CRF Medical NER"
        }

def test_ner_inference():
    """Test NER inference với examples"""
    print("🧪 Testing Medical NER Inference")
    print("=" * 50)
    
    # Initialize inference
    inference = MedicalNERInference()
    
    if inference.model is None:
        print("❌ No trained NER model found. Please train model first!")
        return
    
    # Test cases
    test_cases = [
        "Tôi bị đau đầu dữ dội từ sáng nay",
        "Em bé bị sốt cao và ho nhiều",
        "Uống thuốc paracetamol để giảm đau",
        "Tim đập nhanh khi tập thể dục",
        "Bị viêm họng cấp tính cần điều trị",
        "Đau ở vùng ngực trái kéo dài",
        "Thuốc aspirin có tác dụng chống viêm",
        "Mắt bị đỏ và ngứa nhiều ngày",
        "Dạ dày đau âm ỉ sau khi ăn",
        "Uống vitamin C tăng sức đề kháng"
    ]
    
    print(f"📊 Testing {len(test_cases)} examples:\n")
    
    for i, text in enumerate(test_cases, 1):
        print(f"{i:2d}. Text: '{text}'")
        
        # Predict NER tags
        predictions, confidences = inference.predict(text, return_confidence=True)
        
        print("    Tokens & Labels:")
        for (token, label), conf in zip(predictions, confidences):
            if label != 'O':
                print(f"      {token:12s} → {label:10s} ({conf:.3f})")
        
        # Extract entities
        entities = inference.extract_entities(text)
        if entities:
            print("    Extracted Entities:")
            for entity_type, entity_list in entities.items():
                if entity_list:
                    print(f"      {entity_type}: {', '.join(entity_list)}")
        else:
            print("    No entities found")
        
        print()
    
    # Model info
    info = inference.get_model_info()
    print(f"📋 NER Model Info:")
    for key, value in info.items():
        print(f"  {key}: {value}")

def interactive_ner_test():
    """Interactive NER testing"""
    print("🤖 Interactive Medical NER Testing")
    print("=" * 40)
    print("Type 'quit' to exit\n")
    
    # Initialize
    inference = MedicalNERInference()
    
    if inference.model is None:
        print("❌ No trained NER model found!")
        return
    
    while True:
        try:
            text = input("Enter medical text: ").strip()
            
            if text.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break
            
            if not text:
                continue
            
            # Predict NER tags
            predictions, confidences = inference.predict(text, return_confidence=True)
            
            print(f"\n🏷️ NER Tags:")
            for (token, label), conf in zip(predictions, confidences):
                color = "🔴" if label != 'O' else "⚪"
                print(f"  {color} {token:15s} → {label:10s} ({conf:.3f})")
            
            # Extract entities
            entities = inference.extract_entities(text)
            if entities:
                print(f"\n🎯 Extracted Entities:")
                for entity_type, entity_list in entities.items():
                    if entity_list:
                        print(f"  {entity_type}: {', '.join(entity_list)}")
            else:
                print("\n❌ No entities found")
            
            print("-" * 40)
            
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Medical NER Inference')
    parser.add_argument('--test', action='store_true', help='Run test examples')
    parser.add_argument('--interactive', action='store_true', help='Interactive testing')
    parser.add_argument('--model', type=str, default='models/medical_ner_best.pth', 
                       help='Path to NER model file')
    
    args = parser.parse_args()
    
    if args.interactive:
        interactive_ner_test()
    elif args.test:
        test_ner_inference()
    else:
        # Default: run both
        test_ner_inference()
        print("\n" + "="*50 + "\n")
        interactive_ner_test()