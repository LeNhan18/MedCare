#!/usr/bin/env python3
"""
Medical NER Training với BERT
Named Entity Recognition cho các entities y tế: SYMPTOM, DRUG, DISEASE, BODY_PART, etc.
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from tqdm import tqdm
import json
import os
from datetime import datetime
import re
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

class NERDataset(Dataset):
    """Dataset class for NER data"""
    
    def __init__(self, texts, labels, word_to_idx, label_to_idx, max_length=128):
        self.texts = texts
        self.labels = labels
        self.word_to_idx = word_to_idx
        self.label_to_idx = label_to_idx
        self.max_length = max_length
        
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        
        # Tokenize và convert to indices
        if isinstance(text, str):
            tokens = text.split()[:self.max_length]
        else:
            tokens = text[:self.max_length]  # text đã là list
        
        token_ids = [self.word_to_idx.get(token, self.word_to_idx['<UNK>']) for token in tokens]
        
        # Convert labels to indices
        label_ids = [self.label_to_idx[l] for l in label[:len(tokens)]]
        
        # Padding
        while len(token_ids) < self.max_length:
            token_ids.append(self.word_to_idx['<PAD>'])
            label_ids.append(self.label_to_idx['O'])
        
        return {
            'input_ids': torch.tensor(token_ids, dtype=torch.long),
            'labels': torch.tensor(label_ids, dtype=torch.long),
            'attention_mask': torch.tensor([1 if x != self.word_to_idx['<PAD>'] else 0 for x in token_ids], dtype=torch.long)
        }

class BiLSTM_CRF_NER(nn.Module):
    """BiLSTM + CRF model for NER"""
    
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
        
        # CRF layer (simplified - using linear for now)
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

class MedicalNERTrainer:
    """Trainer cho Medical NER model"""
    
    def __init__(self, embedding_dim=100, hidden_dim=128):
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"🔧 Using device: {self.device}")
        
        # Vocabularies
        self.word_to_idx = {'<PAD>': 0, '<UNK>': 1}
        self.label_to_idx = {'O': 0}  # Outside entity
        self.idx_to_label = {0: 'O'}
        
        self.model = None
        self.training_history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }
    
    def load_ner_data(self, csv_path=None):
        """Load NER dataset"""
        print("📂 Loading NER data...")
        
        if csv_path is None:
            # Auto-detect NER datasets
            data_dir = "data"
            possible_files = [
                "ner_training_dataset_processed.csv"
            ]
            
            csv_path = None
            for filename in possible_files:
                full_path = os.path.join(data_dir, filename)
                if os.path.exists(full_path):
                    csv_path = full_path
                    print(f"✅ Found NER dataset: {filename}")
                    break
            
            if csv_path is None:
                # Create sample data if no dataset found
                return self._create_sample_ner_data()
        
        # Load CSV
        df = pd.read_csv(csv_path, encoding='utf-8')
        print(f"📊 Loaded {len(df)} NER samples")
        
        # Parse NER data
        texts, labels = self._parse_ner_csv(df)
        
        print(f"✅ Parsed {len(texts)} sentences")
        return texts, labels
    
    def _parse_ner_csv(self, df):
        """Parse NER CSV data"""
        texts = []
        labels = []
        
        # Expected columns: sentence, labels (BIO format)
        if 'sentence' in df.columns and 'labels' in df.columns:
            for _, row in df.iterrows():
                try:
                    sentence = str(row['sentence']).strip()
                    label_str = str(row['labels']).strip()
                    
                    if sentence and label_str and sentence != 'nan' and label_str != 'nan':
                        # Parse labels
                        tokens = sentence.split()
                        token_labels = label_str.split()
                        
                        if len(tokens) == len(token_labels):
                            texts.append(tokens)
                            labels.append(token_labels)
                        
                except Exception as e:
                    continue
        
        # Alternative: try different column names
        elif 'text' in df.columns:
            # Generate labels from text using simple patterns
            texts, labels = self._generate_labels_from_text(df)
        
        return texts, labels
    
    def _generate_labels_from_text(self, df):
        """Generate NER labels from plain text using medical patterns"""
        print("🏷️ Generating NER labels from text patterns...")
        
        texts = []
        labels = []
        
        # Medical entity patterns
        symptom_patterns = [
            'đau đầu', 'đau bụng', 'sốt', 'ho', 'khó thở', 'chóng mặt',
            'buồn nôn', 'tiêu chảy', 'táo bón', 'mệt mỏi', 'mất ngủ',
            'đau ngực', 'đau lưng', 'ngứa', 'sưng', 'viêm'
        ]
        
        drug_patterns = [
            'paracetamol', 'aspirin', 'ibuprofen', 'amoxicillin', 
            'omeprazole', 'thuốc', 'vitamin', 'insulin'
        ]
        
        body_part_patterns = [
            'đầu', 'mắt', 'tai', 'mũi', 'miệng', 'cổ', 'vai', 'tay',
            'ngực', 'bụng', 'lưng', 'chân', 'tim', 'phổi', 'gan', 'thận'
        ]
        
        for _, row in df.iterrows():
            try:
                text = str(row['text']).strip().strip('"').lower()
                if not text or text == 'nan':
                    continue
                
                tokens = text.split()
                token_labels = ['O'] * len(tokens)
                
                # Label symptoms
                for i, token in enumerate(tokens):
                    labeled = False
                    
                    # Check multi-word patterns first
                    for j in range(min(3, len(tokens) - i)):
                        phrase = ' '.join(tokens[i:i+j+1])
                        
                        if phrase in symptom_patterns:
                            for k in range(j+1):
                                token_labels[i+k] = 'B-SYMPTOM' if k == 0 else 'I-SYMPTOM'
                            labeled = True
                            break
                        elif phrase in drug_patterns:
                            for k in range(j+1):
                                token_labels[i+k] = 'B-DRUG' if k == 0 else 'I-DRUG'
                            labeled = True
                            break
                        elif phrase in body_part_patterns:
                            for k in range(j+1):
                                token_labels[i+k] = 'B-BODY_PART' if k == 0 else 'I-BODY_PART'
                            labeled = True
                            break
                    
                    # Single word patterns
                    if not labeled:
                        if any(pattern in token for pattern in ['đau', 'sốt', 'ho']):
                            token_labels[i] = 'B-SYMPTOM'
                        elif any(pattern in token for pattern in drug_patterns):
                            token_labels[i] = 'B-DRUG'
                        elif token in body_part_patterns:
                            token_labels[i] = 'B-BODY_PART'
                
                texts.append(tokens)
                labels.append(token_labels)
                
            except Exception as e:
                continue
        
        print(f"✅ Generated labels for {len(texts)} sentences")
        return texts, labels
    
    def _create_sample_ner_data(self):
        """Create sample NER data if no dataset found"""
        print("🆕 Creating sample NER data...")
        
        sample_data = [
            (["Tôi", "bị", "đau", "đầu", "dữ", "dội"], 
             ["O", "O", "B-SYMPTOM", "I-SYMPTOM", "O", "O"]),
            (["Uống", "thuốc", "paracetamol", "để", "giảm", "đau"], 
             ["O", "O", "B-DRUG", "O", "O", "B-SYMPTOM"]),
            (["Đau", "ở", "vùng", "ngực", "trái"], 
             ["B-SYMPTOM", "O", "O", "B-BODY_PART", "O"]),
            (["Bị", "viêm", "họng", "cấp", "tính"], 
             ["O", "B-DISEASE", "I-DISEASE", "O", "O"]),
            (["Tim", "đập", "nhanh", "bất", "thường"], 
             ["B-BODY_PART", "O", "O", "O", "O"])
        ]
        
        texts, labels = zip(*sample_data)
        return list(texts), list(labels)
    
    def build_vocabularies(self, texts, labels):
        """Build word and label vocabularies"""
        print("📚 Building vocabularies...")
        
        # Build word vocabulary
        for text in texts:
            for token in text:
                if token not in self.word_to_idx:
                    self.word_to_idx[token] = len(self.word_to_idx)
        
        # Build label vocabulary
        for label_seq in labels:
            for label in label_seq:
                if label not in self.label_to_idx:
                    idx = len(self.label_to_idx)
                    self.label_to_idx[label] = idx
                    self.idx_to_label[idx] = label
        
        print(f"📊 Vocabulary: {len(self.word_to_idx)} words, {len(self.label_to_idx)} labels")
        print(f"🏷️ Labels: {list(self.label_to_idx.keys())}")
    
    def prepare_data(self, texts, labels, test_size=0.2, val_size=0.1):
        """Prepare train/val/test datasets"""
        print("\n🔄 Preparing NER datasets...")
        
        # Split data
        X_train, X_temp, y_train, y_temp = train_test_split(
            texts, labels, test_size=test_size + val_size, random_state=42
        )
        
        val_ratio = val_size / (test_size + val_size)
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=1-val_ratio, random_state=42
        )
        
        print(f"📊 Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
        
        # Create datasets
        train_dataset = NERDataset(X_train, y_train, self.word_to_idx, self.label_to_idx)
        val_dataset = NERDataset(X_val, y_val, self.word_to_idx, self.label_to_idx)
        test_dataset = NERDataset(X_test, y_test, self.word_to_idx, self.label_to_idx)
        
        return train_dataset, val_dataset, test_dataset
    
    def create_model(self):
        """Create NER model"""
        print(f"\n🏗️ Creating NER model...")
        
        vocab_size = len(self.word_to_idx)
        num_labels = len(self.label_to_idx)
        
        self.model = BiLSTM_CRF_NER(
            vocab_size=vocab_size,
            embedding_dim=self.embedding_dim,
            hidden_dim=self.hidden_dim,
            num_labels=num_labels,
            dropout=0.1
        )
        
        self.model.to(self.device)
        
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"📈 Total parameters: {total_params:,}")
        
        return self.model
    
    def train_epoch(self, model, dataloader, optimizer, criterion):
        """Train for one epoch"""
        model.train()
        total_loss = 0
        correct_predictions = 0
        total_predictions = 0
        
        progress_bar = tqdm(dataloader, desc="Training")
        
        for batch in progress_bar:
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            optimizer.zero_grad()
            
            # Forward pass
            outputs = model(input_ids, attention_mask)
            
            # Reshape for loss calculation
            outputs = outputs.view(-1, outputs.size(-1))
            labels = labels.view(-1)
            
            # Ignore padding tokens in loss
            mask = (input_ids.view(-1) != 0)  # 0 is padding idx
            outputs = outputs[mask]
            labels = labels[mask]
            
            loss = criterion(outputs, labels)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            # Statistics
            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            correct_predictions += (predicted == labels).sum().item()
            total_predictions += labels.size(0)
            
            # Update progress
            current_acc = correct_predictions / total_predictions
            progress_bar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{current_acc:.4f}'
            })
        
        avg_loss = total_loss / len(dataloader)
        avg_acc = correct_predictions / total_predictions
        
        return avg_loss, avg_acc
    
    def validate_epoch(self, model, dataloader, criterion):
        """Validate for one epoch"""
        model.eval()
        total_loss = 0
        correct_predictions = 0
        total_predictions = 0
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Validation"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = model(input_ids, attention_mask)
                
                # Reshape for loss calculation
                outputs = outputs.view(-1, outputs.size(-1))
                labels = labels.view(-1)
                
                # Ignore padding tokens
                mask = (input_ids.view(-1) != 0)
                outputs = outputs[mask]
                labels = labels[mask]
                
                loss = criterion(outputs, labels)
                
                total_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                correct_predictions += (predicted == labels).sum().item()
                total_predictions += labels.size(0)
        
        avg_loss = total_loss / len(dataloader)
        avg_acc = correct_predictions / total_predictions
        
        return avg_loss, avg_acc
    
    def train(self, train_dataset, val_dataset, epochs=10, batch_size=16, learning_rate=0.001):
        """Train the NER model"""
        print(f"\n🚀 Starting NER training for {epochs} epochs...")
        
        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        # Loss and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        
        best_val_acc = 0
        patience = 3
        patience_counter = 0
        
        for epoch in range(epochs):
            print(f"\n📅 Epoch {epoch + 1}/{epochs}")
            print("-" * 50)
            
            # Train
            train_loss, train_acc = self.train_epoch(
                self.model, train_loader, optimizer, criterion
            )
            
            # Validate
            val_loss, val_acc = self.validate_epoch(
                self.model, val_loader, criterion
            )
            
            # Save history
            self.training_history['train_loss'].append(train_loss)
            self.training_history['train_acc'].append(train_acc)
            self.training_history['val_loss'].append(val_loss)
            self.training_history['val_acc'].append(val_acc)
            
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
            
            # Early stopping
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                self.save_model("models/medical_ner_best.pth")
                print(f"✅ New best validation accuracy: {val_acc:.4f}")
            else:
                patience_counter += 1
                print(f"⏳ Patience: {patience_counter}/{patience}")
                
                if patience_counter >= patience:
                    print("🛑 Early stopping triggered!")
                    break
        
        print(f"\n🎉 Training completed! Best validation accuracy: {best_val_acc:.4f}")
        return best_val_acc
    
    def evaluate(self, test_dataset):
        """Evaluate NER model"""
        print("\n🧪 Evaluating NER model...")
        
        test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
        
        self.model.eval()
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for batch in tqdm(test_loader, desc="Testing"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(input_ids, attention_mask)
                predictions = torch.argmax(outputs, dim=-1)
                
                # Convert to lists (ignore padding)
                for i in range(input_ids.size(0)):
                    mask = attention_mask[i].cpu().numpy()
                    pred_seq = predictions[i].cpu().numpy()
                    label_seq = labels[i].cpu().numpy()
                    
                    # Only include non-padding tokens
                    valid_length = mask.sum()
                    all_predictions.extend(pred_seq[:valid_length])
                    all_labels.extend(label_seq[:valid_length])
        
        # Calculate accuracy
        accuracy = accuracy_score(all_labels, all_predictions)
        
        # Classification report
        label_names = list(self.idx_to_label.values())
        report = classification_report(
            all_labels, all_predictions,
            target_names=label_names,
            digits=4,
            zero_division=0
        )
        
        print(f"\n📊 NER Test Results:")
        print(f"🎯 Token-level accuracy: {accuracy:.4f}")
        print("\n📋 Classification Report:")
        print(report)
        
        return accuracy
    
    def save_model(self, path):
        """Save NER model"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        model_data = {
            'model_state_dict': self.model.state_dict(),
            'word_to_idx': self.word_to_idx,
            'label_to_idx': self.label_to_idx,
            'idx_to_label': self.idx_to_label,
            'embedding_dim': self.embedding_dim,
            'hidden_dim': self.hidden_dim,
            'training_history': self.training_history,
            'timestamp': datetime.now().isoformat()
        }
        
        torch.save(model_data, path)
        print(f"💾 NER Model saved to: {path}")
    
    def predict(self, text):
        """Predict NER tags for text"""
        self.model.eval()
        
        if isinstance(text, str):
            tokens = text.split()
        else:
            tokens = text  # text đã là list
            
        token_ids = [self.word_to_idx.get(token, self.word_to_idx['<UNK>']) for token in tokens]
        
        # Prepare input
        input_ids = torch.tensor([token_ids], dtype=torch.long).to(self.device)
        attention_mask = torch.tensor([[1] * len(token_ids)], dtype=torch.long).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(input_ids, attention_mask)
            predictions = torch.argmax(outputs, dim=-1)
        
        # Convert to labels
        pred_labels = [self.idx_to_label[idx.item()] for idx in predictions[0]]
        
        return list(zip(tokens, pred_labels[:len(tokens)]))

def main():
    """Main NER training script"""
    print("🏥 Medical NER Training - Vietnamese Medical Entities")
    print("=" * 60)
    
    # Initialize trainer
    trainer = MedicalNERTrainer(embedding_dim=100, hidden_dim=128)
    
    # Load NER data
    texts, labels = trainer.load_ner_data()
    
    # Build vocabularies
    trainer.build_vocabularies(texts, labels)
    
    # Prepare datasets
    train_dataset, val_dataset, test_dataset = trainer.prepare_data(texts, labels)
    
    # Create model
    model = trainer.create_model()
    
    # Train model
    best_acc = trainer.train(
        train_dataset, val_dataset,
        epochs=15,
        batch_size=16,
        learning_rate=0.001
    )
    
    # Evaluate
    test_acc = trainer.evaluate(test_dataset)
    
    # Save final model
    trainer.save_model("models/medical_ner_final.pth")
    
    print(f"\n🎉 NER Training completed!")
    print(f"📊 Best validation accuracy: {best_acc:.4f}")
    print(f"🧪 Test accuracy: {test_acc:.4f}")
    
    # Quick test
    print("\n🧪 Quick NER test examples:")
    test_texts = [
        "Tôi bị đau đầu dữ dội",
        "Uống thuốc paracetamol để giảm sốt",
        "Tim đập nhanh và khó thở",
        "Bị viêm họng cấp tính"
    ]
    
    for text in test_texts:
        entities = trainer.predict(text)
        print(f"'{text}':")
        for token, label in entities:
            if label != 'O':
                print(f"  {token} → {label}")
        print()

if __name__ == "__main__":
    main()