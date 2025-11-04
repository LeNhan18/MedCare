#!/usr/bin/env python3
"""
Medical NER Training với PhoBERT
Sử dụng PhoBERT (vinai/phobert-base) để train NER cho tiếng Việt y tế
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, f1_score
from tqdm import tqdm
import json
import os
import ast
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Import plotting libraries
import matplotlib.pyplot as plt
import seaborn as sns
plt.style.use('default')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 8)

# Import transformers and optimizers
try:
    from transformers import (
        AutoTokenizer, AutoModel, AutoConfig,
        get_linear_schedule_with_warmup
    )
    # AdamW đã được chuyển từ transformers sang torch.optim
    try:
        from transformers import AdamW
    except ImportError:
        from torch.optim import AdamW
    
    print("✅ Transformers library imported successfully")
except ImportError:
    print("❌ Transformers library not found. Installing...")
    import subprocess
    subprocess.run(["pip", "install", "transformers", "torch", "torchvision"])
    from transformers import (
        AutoTokenizer, AutoModel, AutoConfig,
        get_linear_schedule_with_warmup
    )
    try:
        from transformers import AdamW
    except ImportError:
        from torch.optim import AdamW

class PhoBERTNERDataset(Dataset):
    """Dataset cho PhoBERT NER"""
    
    def __init__(self, texts, labels, tokenizer, label_to_idx, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.label_to_idx = label_to_idx
        self.max_length = max_length
        
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        # Get text and labels
        if isinstance(self.texts[idx], list):
            words = self.texts[idx]
            word_labels = self.labels[idx]
        else:
            words = self.texts[idx].split()
            word_labels = self.labels[idx].split()
        
        # Ensure same length
        if len(words) != len(word_labels):
            min_len = min(len(words), len(word_labels))
            words = words[:min_len]
            word_labels = word_labels[:min_len]
        
        # Limit sequence length before tokenization
        if len(words) > self.max_length - 2:  # Reserve space for special tokens
            words = words[:self.max_length - 2]
            word_labels = word_labels[:self.max_length - 2]
        
        # Simple tokenization approach - join words first
        text = ' '.join(words)
        
        # Tokenize the joined text
        tokenized_inputs = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        # Simple label alignment: assign labels to tokens
        aligned_labels = []
        input_ids = tokenized_inputs['input_ids'].squeeze()
        
        for i, token_id in enumerate(input_ids):
            token = self.tokenizer.decode([token_id])
            
            # Special tokens get 'O' label
            if token in ['<s>', '</s>', '<pad>', '<unk>'] or token_id in [0, 1, 2, 3]:
                aligned_labels.append(self.label_to_idx['O'])
            else:
                # For content tokens, assign label based on position
                # This is a simplified approach - map to word position
                word_idx = min(i - 1, len(word_labels) - 1)  # -1 for <s> token
                if word_idx >= 0 and word_idx < len(word_labels):
                    label = word_labels[word_idx]
                    aligned_labels.append(self.label_to_idx.get(label, self.label_to_idx['O']))
                else:
                    aligned_labels.append(self.label_to_idx['O'])
        
        # Ensure we have the right number of labels
        while len(aligned_labels) < self.max_length:
            aligned_labels.append(self.label_to_idx['O'])
        
        aligned_labels = aligned_labels[:self.max_length]
        
        return {
            'input_ids': input_ids,
            'attention_mask': tokenized_inputs['attention_mask'].squeeze(),
            'labels': torch.tensor(aligned_labels, dtype=torch.long)
        }

class PhoBERTForNER(nn.Module):
    """PhoBERT model for NER"""
    
    def __init__(self, model_name, num_labels, dropout=0.3):
        super(PhoBERTForNER, self).__init__()
        
        self.num_labels = num_labels
        
        # Load PhoBERT
        self.config = AutoConfig.from_pretrained(model_name)
        self.phobert = AutoModel.from_pretrained(model_name)
        
        # Dropout và classifier
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.config.hidden_size, num_labels)
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(self.config.hidden_size)
        
    def forward(self, input_ids, attention_mask=None, labels=None):
        # PhoBERT outputs
        outputs = self.phobert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # Get sequence output
        sequence_output = outputs.last_hidden_state
        sequence_output = self.layer_norm(sequence_output)
        sequence_output = self.dropout(sequence_output)
        
        # Classification
        logits = self.classifier(sequence_output)
        
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            # Only compute loss on non-masked tokens
            if attention_mask is not None:
                active_loss = attention_mask.view(-1) == 1
                active_logits = logits.view(-1, self.num_labels)
                active_labels = torch.where(
                    active_loss,
                    labels.view(-1),
                    torch.tensor(loss_fct.ignore_index).type_as(labels)
                )
                loss = loss_fct(active_logits, active_labels)
            else:
                loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
        
        return {
            'loss': loss,
            'logits': logits
        }

def create_sample_ner_data():
    """Tạo dữ liệu mẫu để test"""
    print("🆕 Creating sample NER data for testing...")
    
    sample_data = [
        ("Tôi bị đau đầu dữ dội từ sáng nay", 
         ["O", "O", "B-SYMPTOM", "I-SYMPTOM", "O", "O", "O", "O"]),
        ("Uống thuốc paracetamol 500mg để giảm sốt",
         ["O", "O", "B-MEDICATION", "B-DOSAGE", "O", "O", "B-SYMPTOM"]),
        ("Tim đập nhanh và khó thở ở ngực",
         ["B-BODY_PART", "O", "O", "O", "B-SYMPTOM", "I-SYMPTOM", "O", "B-BODY_PART"]),
        ("Bị viêm họng cấp tính kéo dài một tuần",
         ["O", "B-DISEASE", "I-DISEASE", "O", "O", "O", "O", "O", "B-DURATION"]),
        ("Đau bụng sau khi ăn có thể do dị ứng",
         ["B-SYMPTOM", "I-SYMPTOM", "O", "O", "O", "O", "O", "O", "B-DISEASE", "I-DISEASE"]),
        ("Mắt bị đỏ và ngứa có thể viêm kết mạc",
         ["B-BODY_PART", "O", "B-SYMPTOM", "O", "B-SYMPTOM", "O", "O", "B-DISEASE", "I-DISEASE", "I-DISEASE"]),
        ("Uống aspirin 100mg hàng ngày để chống đông máu",
         ["O", "B-MEDICATION", "B-DOSAGE", "O", "O", "O", "O", "O", "O"]),
        ("Bị cao huyết áp cần theo dõi thường xuyên",
         ["O", "B-DISEASE", "I-DISEASE", "I-DISEASE", "O", "O", "O", "O", "O"]),
        ("Phổi có đờm ho dai dẳng mấy tuần nay",
         ["B-BODY_PART", "O", "B-SYMPTOM", "B-SYMPTOM", "O", "O", "B-DURATION", "I-DURATION", "O"]),
        ("Gan tăng enzyme cần xét nghiệm thêm",
         ["B-BODY_PART", "O", "B-SYMPTOM", "O", "O", "O", "O"])
    ]
    
    texts = []
    labels = []
    
    # Expand sample data
    for i in range(20):  # Create 200 samples
        for text_str, label_seq in sample_data:
            tokens = text_str.split()
            # Add slight variations
            if i > 0:
                # Add noise occasionally
                import random
                if random.random() < 0.3:
                    # Add "rất" or "hơi" randomly
                    modifiers = ["rất", "hơi", "khá", "cực kỳ"]
                    if "đau" in text_str or "sốt" in text_str:
                        modifier = random.choice(modifiers)
                        tokens = tokens[:2] + [modifier] + tokens[2:]
                        label_seq = label_seq[:2] + ["O"] + label_seq[2:]
            
            texts.append(tokens)
            labels.append(label_seq[:len(tokens)])  # Ensure same length
    
    print(f"✅ Created {len(texts)} sample NER entries")
    return texts, labels

def parse_ner_data_advanced(csv_path):
    """Parse NER data with better entity handling"""
    print(f"📂 Loading NER data from: {csv_path}")
    
    try:
        df = pd.read_csv(csv_path, encoding='utf-8')
        print(f"📊 Raw data: {len(df)} samples")
        print(f"📋 Columns: {list(df.columns)}")
    except Exception as e:
        print(f"❌ Error reading CSV: {e}")
        return [], []
    
    texts = []
    labels = []
    entity_stats = {}
    
    # Check if this is already processed data (sentence, labels format)
    if 'sentence' in df.columns and 'labels' in df.columns:
        print("📋 Detected processed data format (sentence, labels)")
        
        for idx, row in df.iterrows():
            try:
                sentence = str(row['sentence']).strip()
                labels_str = str(row['labels']).strip()
                
                if sentence != 'nan' and labels_str != 'nan':
                    tokens = sentence.split()
                    label_list = labels_str.split()
                    
                    if len(tokens) == len(label_list) and len(tokens) > 0:
                        texts.append(tokens)
                        labels.append(label_list)
                        
                        # Count entities
                        for label in label_list:
                            if label.startswith('B-'):
                                entity_type = label[2:]
                                entity_stats[entity_type] = entity_stats.get(entity_type, 0) + 1
                                
            except Exception as e:
                continue
        
        print(f"✅ Processed: {len(texts)} valid samples from processed format")
        print(f"📊 Entity distribution:")
        for entity_type, count in sorted(entity_stats.items()):
            print(f"   {entity_type}: {count}")
        
        return texts, labels
    
    # Otherwise parse raw format (text, entities)
    
    for idx, row in df.iterrows():
        try:
            # Clean text
            text = str(row['text']).strip().strip('"')
            entities_str = str(row['entities']).strip().strip('"')
            
            if text == 'nan' or entities_str == 'nan' or not text or not entities_str:
                continue
            
            # Parse entities JSON
            try:
                entities_str = entities_str.replace('""', '"')
                entities = json.loads(entities_str)
            except:
                try:
                    entities = ast.literal_eval(entities_str)
                except:
                    continue
            
            if not entities or not isinstance(entities, list):
                continue
            
            # Tokenize text
            tokens = text.split()
            if len(tokens) < 2 or len(tokens) > 50:
                continue
                
            bio_labels = ['O'] * len(tokens)
            
            # Remove duplicate entities
            unique_entities = []
            seen_entities = set()
            
            for ent in entities:
                ent_text = ent.get('text', '').strip()
                ent_label = ent.get('label', '').strip()
                ent_start = ent.get('start', 0)
                ent_end = ent.get('end', 0)
                
                if ent_text and ent_label:
                    entity_key = (ent_text.lower(), ent_label, ent_start, ent_end)
                    if entity_key not in seen_entities:
                        seen_entities.add(entity_key)
                        unique_entities.append(ent)
                        
                        # Count entity types
                        entity_stats[ent_label] = entity_stats.get(ent_label, 0) + 1
            
            # Map entities to tokens using better alignment
            text_lower = text.lower()
            for entity in unique_entities:
                ent_text = entity.get('text', '').strip().lower()
                ent_label = entity.get('label', '').strip()
                ent_start = entity.get('start', 0)
                
                if ent_text and ent_label and ent_text in text_lower:
                    # Find matching tokens
                    ent_tokens = ent_text.split()
                    
                    for i in range(len(tokens) - len(ent_tokens) + 1):
                        # Check if tokens match
                        match = True
                        for j, ent_token in enumerate(ent_tokens):
                            if ent_token not in tokens[i + j].lower():
                                match = False
                                break
                        
                        if match:
                            # Apply BIO tagging
                            for j in range(len(ent_tokens)):
                                if i + j < len(bio_labels) and bio_labels[i + j] == 'O':
                                    if j == 0:
                                        bio_labels[i + j] = f'B-{ent_label}'
                                    else:
                                        bio_labels[i + j] = f'I-{ent_label}'
                            break
            
            # Skip if no entities found
            entity_count = sum(1 for label in bio_labels if label.startswith('B-'))
            if entity_count == 0:
                continue
            
            texts.append(tokens)
            labels.append(bio_labels)
            
        except Exception as e:
            continue
    
    print(f"✅ Processed: {len(texts)} valid samples")
    print(f"📊 Entity distribution:")
    for entity_type, count in sorted(entity_stats.items()):
        print(f"   {entity_type}: {count}")
    
    return texts, labels

def create_stratified_splits(texts, labels):
    """Create stratified splits based on entity density"""
    print("\n🔄 Creating stratified data splits...")
    
    # Calculate entity density for stratification
    entity_densities = []
    for label_seq in labels:
        entity_count = sum(1 for l in label_seq if l.startswith('B-'))
        density = entity_count / len(label_seq)
        # Discretize density into bins
        density_bin = min(int(density * 10), 5)
        entity_densities.append(density_bin)
    
    # Stratified split
    X_train, X_temp, y_train, y_temp = train_test_split(
        texts, labels,
        test_size=0.3,
        random_state=42,
        stratify=entity_densities
    )
    
    # Further split temp into val and test
    temp_densities = []
    for label_seq in y_temp:
        entity_count = sum(1 for l in label_seq if l.startswith('B-'))
        density = entity_count / len(label_seq)
        density_bin = min(int(density * 10), 5)
        temp_densities.append(density_bin)
    
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=0.5,
        random_state=42,
        stratify=temp_densities
    )
    
    print(f"📊 Data splits:")
    print(f"   Train: {len(X_train)} samples")
    print(f"   Validation: {len(X_val)} samples")
    print(f"   Test: {len(X_test)} samples")
    
    return X_train, X_val, X_test, y_train, y_val, y_test

def train_phobert_ner(model, train_loader, val_loader, epochs=10, lr=2e-5):
    """Train PhoBERT NER với optimization"""
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔧 Using device: {device}")
    
    model.to(device)
    
    # Optimizer và scheduler
    optimizer = AdamW(model.parameters(), lr=lr, eps=1e-8)
    
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps
    )
    
    # Training history
    history = {
        'train_loss': [], 'train_f1': [], 'train_acc': [],
        'val_loss': [], 'val_f1': [], 'val_acc': []
    }
    
    best_val_f1 = 0
    patience = 3
    patience_counter = 0
    
    for epoch in range(epochs):
        print(f"\n📅 Epoch {epoch + 1}/{epochs}")
        print("=" * 50)
        
        # Training
        model.train()
        total_train_loss = 0
        train_predictions = []
        train_true_labels = []
        
        train_pbar = tqdm(train_loader, desc="Training")
        for batch in train_pbar:
            # Move to device
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            # Zero gradients
            optimizer.zero_grad()
            
            # Forward pass
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            
            loss = outputs['loss']
            logits = outputs['logits']
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            # Update weights
            optimizer.step()
            scheduler.step()
            
            # Statistics
            total_train_loss += loss.item()
            
            # Get predictions for F1 calculation
            predictions = torch.argmax(logits, dim=-1)
            
            # Flatten and filter out padding/special tokens
            flat_predictions = predictions.view(-1).cpu().numpy()
            flat_labels = labels.view(-1).cpu().numpy()
            flat_attention = attention_mask.view(-1).cpu().numpy()
            
            # Only keep non-padding tokens
            for pred, label, att in zip(flat_predictions, flat_labels, flat_attention):
                if att == 1 and label != -100:  # Valid token
                    train_predictions.append(pred)
                    train_true_labels.append(label)
            
            # Update progress bar
            train_pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        # Calculate training metrics
        avg_train_loss = total_train_loss / len(train_loader)
        train_f1 = f1_score(train_true_labels, train_predictions, average='weighted', zero_division=0)
        # Token-level accuracy (safe guard if empty)
        if len(train_true_labels) > 0:
            train_acc = accuracy_score(train_true_labels, train_predictions)
        else:
            train_acc = 0.0
        
        # Validation
        model.eval()
        total_val_loss = 0
        val_predictions = []
        val_true_labels = []
        
        with torch.no_grad():
            val_pbar = tqdm(val_loader, desc="Validation")
            for batch in val_pbar:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                loss = outputs['loss']
                logits = outputs['logits']
                
                total_val_loss += loss.item()
                
                # Get predictions
                predictions = torch.argmax(logits, dim=-1)
                
                # Flatten and filter
                flat_predictions = predictions.view(-1).cpu().numpy()
                flat_labels = labels.view(-1).cpu().numpy()
                flat_attention = attention_mask.view(-1).cpu().numpy()
                
                for pred, label, att in zip(flat_predictions, flat_labels, flat_attention):
                    if att == 1 and label != -100:
                        val_predictions.append(pred)
                        val_true_labels.append(label)
                
                val_pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        # Calculate validation metrics
        avg_val_loss = total_val_loss / len(val_loader)
        val_f1 = f1_score(val_true_labels, val_predictions, average='weighted', zero_division=0)
        if len(val_true_labels) > 0:
            val_acc = accuracy_score(val_true_labels, val_predictions)
        else:
            val_acc = 0.0
        
        # Update history
        history['train_loss'].append(avg_train_loss)
        history['train_f1'].append(train_f1)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(avg_val_loss)
        history['val_f1'].append(val_f1)
        history['val_acc'].append(val_acc)

        # Print epoch results
        print(f"\n📊 Epoch {epoch + 1} Results:")
        print(f"   Train Loss: {avg_train_loss:.4f}, Train F1: {train_f1:.4f}, Train Acc: {train_acc:.4f}")
        print(f"   Val Loss: {avg_val_loss:.4f}, Val F1: {val_f1:.4f}, Val Acc: {val_acc:.4f}")

        # Early stopping based on F1 score
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            patience_counter = 0

            # Save best model
            os.makedirs("models", exist_ok=True)
            torch.save(model.state_dict(), "models/phobert_ner_best.pth")
            print(f"✅ New best validation F1: {val_f1:.4f}")
        else:
            patience_counter += 1
            print(f"⏳ Patience: {patience_counter}/{patience}")

            if patience_counter >= patience:
                print("🛑 Early stopping triggered!")
                break

    return model, history, best_val_f1

def plot_training_metrics(history, save_path="visualizations"):
    """Vẽ biểu đồ training metrics trong quá trình training"""
    os.makedirs(save_path, exist_ok=True)
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Create subplots với 6 biểu đồ (3x2)
    fig, ((ax1, ax2), (ax3, ax4), (ax5, ax6)) = plt.subplots(3, 2, figsize=(16, 18))
    
    # Loss curves
    ax1.plot(epochs, history['train_loss'], 'b-o', label='Training Loss', linewidth=2)
    ax1.plot(epochs, history['val_loss'], 'r-s', label='Validation Loss', linewidth=2)
    ax1.set_title('📉 Training & Validation Loss', fontweight='bold', fontsize=14)
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # F1 Score curves
    ax2.plot(epochs, history['train_f1'], 'b-o', label='Training F1', linewidth=2, markersize=6)
    ax2.plot(epochs, history['val_f1'], 'r-s', label='Validation F1', linewidth=2, markersize=6)
    ax2.set_title('📈 Training & Validation F1 Score', fontweight='bold', fontsize=14)
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('F1 Score')
    ax2.set_ylim([0, 1])
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Accuracy curves - CHÍNH
    ax3.plot(epochs, history['train_acc'], 'g-^', label='Training Accuracy', linewidth=3, markersize=8)
    ax3.plot(epochs, history['val_acc'], 'm-d', label='Validation Accuracy', linewidth=3, markersize=8)
    ax3.set_title('🎯 TRAINING & VALIDATION ACCURACY', fontweight='bold', fontsize=16, color='darkgreen')
    ax3.set_xlabel('Epochs', fontweight='bold')
    ax3.set_ylabel('Accuracy', fontweight='bold')
    ax3.set_ylim([0, 1])
    ax3.legend(loc='best', fontsize=12)
    ax3.grid(True, alpha=0.4)
    
    # Thêm annotation cho accuracy cao nhất
    best_train_acc = max(history['train_acc'])
    best_val_acc = max(history['val_acc'])
    best_train_epoch = history['train_acc'].index(best_train_acc) + 1
    best_val_epoch = history['val_acc'].index(best_val_acc) + 1
    
    ax3.annotate(f'Best Train: {best_train_acc:.3f}\n(Epoch {best_train_epoch})', 
                xy=(best_train_epoch, best_train_acc), 
                xytext=(best_train_epoch+0.5, best_train_acc-0.05),
                arrowprops=dict(arrowstyle='->', color='green', lw=2),
                fontsize=10, fontweight='bold', color='green')
                
    ax3.annotate(f'Best Val: {best_val_acc:.3f}\n(Epoch {best_val_epoch})', 
                xy=(best_val_epoch, best_val_acc), 
                xytext=(best_val_epoch+0.5, best_val_acc+0.05),
                arrowprops=dict(arrowstyle='->', color='magenta', lw=2),
                fontsize=10, fontweight='bold', color='magenta')
    
    # Overfitting analysis
    train_val_f1_gap = [abs(t - v) for t, v in zip(history['train_f1'], history['val_f1'])]
    train_val_acc_gap = [abs(t - v) for t, v in zip(history['train_acc'], history['val_acc'])]
    
    ax4.plot(epochs, train_val_f1_gap, 'orange', linewidth=2, marker='o', label='F1 Gap')
    ax4.plot(epochs, train_val_acc_gap, 'red', linewidth=2, marker='s', label='Accuracy Gap')
    ax4.axhline(y=0.05, color='green', linestyle='--', label='Good (≤0.05)')
    ax4.axhline(y=0.10, color='orange', linestyle='--', label='Warning (≤0.10)')
    ax4.axhline(y=0.15, color='red', linestyle='--', label='Overfitting (>0.15)')
    ax4.set_title('⚠️ Overfitting Analysis (Train-Val Gap)', fontweight='bold', fontsize=14)
    ax4.set_xlabel('Epochs')
    ax4.set_ylabel('Train-Val Gap')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # F1 Performance improvement
    if len(history['val_f1']) > 1:
        val_f1_improvement = [history['val_f1'][i] - history['val_f1'][0] for i in range(len(history['val_f1']))]
        ax5.plot(epochs, val_f1_improvement, 'purple', linewidth=3, marker='d', markersize=6)
        ax5.fill_between(epochs, val_f1_improvement, alpha=0.3, color='purple')
        ax5.set_title('⚡ Validation F1 Improvement', fontweight='bold', fontsize=14)
        ax5.set_xlabel('Epochs')
        ax5.set_ylabel('F1 Improvement from Start')
        ax5.grid(True, alpha=0.3)
    
    # Accuracy improvement 
    if len(history['val_acc']) > 1:
        val_acc_improvement = [history['val_acc'][i] - history['val_acc'][0] for i in range(len(history['val_acc']))]
        train_acc_improvement = [history['train_acc'][i] - history['train_acc'][0] for i in range(len(history['train_acc']))]
        
        ax6.plot(epochs, train_acc_improvement, 'blue', linewidth=3, marker='^', label='Train Acc Improvement', markersize=6)
        ax6.plot(epochs, val_acc_improvement, 'red', linewidth=3, marker='v', label='Val Acc Improvement', markersize=6)
        ax6.fill_between(epochs, val_acc_improvement, alpha=0.2, color='red')
        ax6.fill_between(epochs, train_acc_improvement, alpha=0.2, color='blue')
        ax6.set_title('🎯 ACCURACY IMPROVEMENT FROM START', fontweight='bold', fontsize=14, color='darkblue')
        ax6.set_xlabel('Epochs', fontweight='bold')
        ax6.set_ylabel('Accuracy Improvement', fontweight='bold')
        ax6.legend(fontsize=11)
        ax6.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{save_path}/training_metrics_live.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print metrics summary
    best_val_f1 = max(history['val_f1'])
    best_epoch = history['val_f1'].index(best_val_f1) + 1
    final_gap = abs(history['train_f1'][-1] - history['val_f1'][-1])
    
    # Accuracy metrics
    best_val_acc = max(history['val_acc'])
    best_acc_epoch = history['val_acc'].index(best_val_acc) + 1
    final_acc_gap = abs(history['train_acc'][-1] - history['val_acc'][-1])
    
    print(f"\n Training Metrics Summary:")
    print(f"  Best Validation F1: {best_val_f1:.4f} (Epoch {best_epoch})")
    print(f"  Best Validation Accuracy: {best_val_acc:.4f} (Epoch {best_acc_epoch})")
    print(f"  Final Training F1: {history['train_f1'][-1]:.4f}")
    print(f"  Final Training Accuracy: {history['train_acc'][-1]:.4f}")
    print(f"  Final Validation F1: {history['val_f1'][-1]:.4f}")
    print(f"  Final Validation Accuracy: {history['val_acc'][-1]:.4f}")
    print(f"  Final F1 Train-Val Gap: {final_gap:.4f}")
    print(f"  Final Accuracy Train-Val Gap: {final_acc_gap:.4f}")
    
    if final_gap < 0.05:
        print("    Excellent generalization - no overfitting detected")
    elif final_gap < 0.10:
        print("    Good generalization with minor overfitting")
    else:
        print("  Significant overfitting detected - consider regularization")

def plot_data_insights(texts, labels, save_path="visualizations"):
    """Vẽ biểu đồ insights về dữ liệu"""
    os.makedirs(save_path, exist_ok=True)
    
    # Calculate statistics
    sentence_lengths = [len(text) if isinstance(text, list) else len(text.split()) for text in texts]
    entity_counts = []
    entity_types = {}
    
    for label_seq in labels:
        if isinstance(label_seq, str):
            labels_list = label_seq.split()
        else:
            labels_list = label_seq
            
        entities_in_sentence = sum(1 for label in labels_list if label.startswith('B-'))
        entity_counts.append(entities_in_sentence)
        
        for label in labels_list:
            if label.startswith('B-'):
                entity_type = label[2:]
                entity_types[entity_type] = entity_types.get(entity_type, 0) + 1
    
    # Create plots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # Sentence length distribution
    ax1.hist(sentence_lengths, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
    ax1.axvline(np.mean(sentence_lengths), color='red', linestyle='--', 
                label=f'Mean: {np.mean(sentence_lengths):.1f}')
    ax1.set_title('📏 Sentence Length Distribution', fontweight='bold')
    ax1.set_xlabel('Number of Tokens')
    ax1.set_ylabel('Frequency')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Entity count per sentence
    ax2.hist(entity_counts, bins=max(entity_counts) + 1, alpha=0.7, color='lightcoral', edgecolor='black')
    ax2.axvline(np.mean(entity_counts), color='red', linestyle='--', 
                label=f'Mean: {np.mean(entity_counts):.1f}')
    ax2.set_title('🏷️ Entities per Sentence', fontweight='bold')
    ax2.set_xlabel('Number of Entities')
    ax2.set_ylabel('Frequency')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Entity type distribution
    if entity_types:
        entity_names = list(entity_types.keys())
        entity_counts_by_type = list(entity_types.values())
        
        bars = ax3.bar(entity_names, entity_counts_by_type, color='lightgreen', edgecolor='black')
        ax3.set_title('Entity Type Distribution', fontweight='bold')
        ax3.set_xlabel('Entity Types')
        ax3.set_ylabel('Count')
        ax3.tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}', ha='center', va='bottom')
    
    # Data quality overview
    quality_stats = {
        'Total Samples': len(texts),
        'Avg Tokens': np.mean(sentence_lengths),
        'Avg Entities': np.mean(entity_counts),
        'Entity Types': len(entity_types)
    }
    
    stats_text = '\n'.join([f'{k}: {v:.1f}' if isinstance(v, float) else f'{k}: {v}' 
                           for k, v in quality_stats.items()])
    
    ax4.text(0.1, 0.5, stats_text, fontsize=14, verticalalignment='center',
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue"))
    ax4.set_title(' Dataset Overview', fontweight='bold')
    ax4.axis('off')
    
    plt.tight_layout()
    plt.savefig(f"{save_path}/data_insights.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"\n Data Insights:")
    print(f"    Total samples: {len(texts):,}")
    print(f"    Average sentence length: {np.mean(sentence_lengths):.1f} tokens")
    print(f"    Average entities per sentence: {np.mean(entity_counts):.1f}")
    print(f"    Entity types found: {len(entity_types)}")
    if entity_types:
        print(f"   📋 Most common entity: {max(entity_types.items(), key=lambda x: x[1])}")

def main():
    """Main training function"""
    print(" PhoBERT Medical NER Training")
    print("🇻🇳 Vietnamese Medical Entity Recognition")
    print("=" * 60)
    
    # Model configuration
    MODEL_NAME = "vinai/phobert-base"
    MAX_LENGTH = 128
    BATCH_SIZE = 16
    LEARNING_RATE = 2e-5
    EPOCHS = 15
    
    print(f" Model: {MODEL_NAME}")
    print(f" Max Length: {MAX_LENGTH}")
    print(f" Batch Size: {BATCH_SIZE}")
    
    # Load tokenizer
    print("\n Loading PhoBERT tokenizer...")
    try:
        # Try to load fast tokenizer first
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
        print(" Loaded fast tokenizer")
    except:
        # Fallback to regular tokenizer
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
        print(" Using regular tokenizer (alignment may be simplified)")
    
    # Parse data - try multiple data sources
    data_sources = [
        "data/ner_training_dataset_clean.csv"   
    ]
    
    texts, labels = [], []
    
    for data_file in data_sources:
        if os.path.exists(data_file):
            print(f" Trying to load: {data_file}")
            try:
                texts, labels = parse_ner_data_advanced(data_file)
                if len(texts) >= 50:
                    print(f" Successfully loaded {len(texts)} samples from {data_file}")
                    break
                else:
                    print(f" Only {len(texts)} samples found in {data_file}, trying next source...")
            except Exception as e:
                print(f" Error loading {data_file}: {e}")
                continue
    
    if len(texts) < 50:
        print(" Insufficient data for training!")
        print(" Creating sample data for testing...")
        # Create sample data for testing
        texts, labels = create_sample_ner_data()
        
        if len(texts) < 10:
            print(" Could not create sufficient sample data!")
            return
    
    # Build label vocabulary
    label_to_idx = {'O': 0}
    idx_to_label = {0: 'O'}
    
    for label_seq in labels:
        for label in label_seq:
            if label not in label_to_idx:
                idx = len(label_to_idx)
                label_to_idx[label] = idx
                idx_to_label[idx] = label
    
    print(f"\n Labels ({len(label_to_idx)}):")
    for label, idx in sorted(label_to_idx.items(), key=lambda x: x[1]):
        print(f"   {idx}: {label}")
    
    # Create data splits
    X_train, X_val, X_test, y_train, y_val, y_test = create_stratified_splits(texts, labels)
    
    # Create datasets
    train_dataset = PhoBERTNERDataset(X_train, y_train, tokenizer, label_to_idx, MAX_LENGTH)
    val_dataset = PhoBERTNERDataset(X_val, y_val, tokenizer, label_to_idx, MAX_LENGTH)
    test_dataset = PhoBERTNERDataset(X_test, y_test, tokenizer, label_to_idx, MAX_LENGTH)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # Create model
    print(f"\n Creating PhoBERT NER model...")
    model = PhoBERTForNER(MODEL_NAME, len(label_to_idx), dropout=0.3)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f" Total parameters: {total_params:,}")
    print(f" Trainable parameters: {trainable_params:,}")
    
    # Train model
    print(f"\n Starting PhoBERT NER training...")
    trained_model, history, best_f1 = train_phobert_ner(
        model, train_loader, val_loader, 
        epochs=EPOCHS, lr=LEARNING_RATE
    )
    
    # Save model artifacts
    print(f"\n Saving model artifacts...")
    
    # Save tokenizer and labels
    tokenizer.save_pretrained("models/phobert_ner_tokenizer")
    
    with open("models/phobert_ner_labels.json", 'w', encoding='utf-8') as f:
        json.dump({
            'label_to_idx': label_to_idx,
            'idx_to_label': idx_to_label
        }, f, ensure_ascii=False, indent=2)
    
    # Save training history
    with open("models/phobert_ner_history.json", 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=2)
    
    # Generate comprehensive visualizations
    print(f"\n Generating comprehensive training visualizations...")
    try:
        # Vẽ training metrics
        plot_training_metrics(history)
        
        # Vẽ data insights
        plot_data_insights(texts, labels)
        
        # Tạo confusion matrix nếu có test data
        print("📊 Creating additional analysis plots...")
        
        # Entity type analysis
        all_entity_types = set()
        for label_seq in labels:
            for label in (label_seq if isinstance(label_seq, list) else label_seq.split()):
                if label.startswith('B-'):
                    all_entity_types.add(label[2:])
        
        # Save comprehensive training report
        training_report = {
            'model_config': {
                'model_name': 'vinai/phobert-base',
                'max_length': 128,
                'batch_size': 16,
                'learning_rate': 2e-5,
                'epochs_run': len(history['train_loss'])
            },
            'data_stats': {
                'total_samples': len(texts),
                'train_samples': len(X_train),
                'val_samples': len(X_val),
                'test_samples': len(X_test),
                'entity_types': list(all_entity_types),
                'avg_sentence_length': np.mean([len(t) if isinstance(t, list) else len(t.split()) for t in texts])
            },
            'best_metrics': {
                'best_validation_f1': best_f1,
                'best_epoch': history['val_f1'].index(max(history['val_f1'])) + 1,
                'final_train_f1': history['train_f1'][-1],
                'final_val_f1': history['val_f1'][-1],
                'overfitting_gap': abs(history['train_f1'][-1] - history['val_f1'][-1])
            },
            'training_history': history
        }
        
        os.makedirs("models", exist_ok=True)
        with open("models/training_report.json", 'w', encoding='utf-8') as f:
            json.dump(training_report, f, ensure_ascii=False, indent=2)
        
        print(" Comprehensive visualizations created successfully!")
        print(" Training report saved to: models/training_report.json")
        
    except Exception as e:
        print(f"⚠️ Error creating visualizations: {e}")
        import traceback
        traceback.print_exc()
    
    print(f"\n🎉 PhoBERT NER Training completed!")
    print(f" Best validation F1: {best_f1:.4f}")
    print(f" Model saved to: models/phobert_ner_best.pth")
    print(f" Visualizations saved to: visualizations/")
    print(f" Generated files:")
    print(f"    visualizations/training_metrics_live.png")
    print(f"    visualizations/data_insights.png")
    print(f"    models/training_report.json")
    print(f"    models/phobert_ner_best.pth")
    print(f"    models/phobert_ner_labels.json")
    print(f"    models/phobert_ner_history.json")
    
    # Quick inference test
    print(f"\n🧪 Quick inference test:")
    test_sentences = [
        "Tôi bị đau đầu dữ dội từ sáng nay",
        "Uống thuốc paracetamol 500mg để giảm sốt",
        "Tim đập nhanh và khó thở ở ngực"
    ]
    
    model.eval()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    for sentence in test_sentences:
        print(f"\nInput: '{sentence}'")
        
        # Tokenize
        inputs = tokenizer(
            sentence.split(),
            truncation=True,
            padding='max_length',
            max_length=MAX_LENGTH,
            is_split_into_words=True,
            return_tensors='pt'
        )
        
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model(**inputs)
            predictions = torch.argmax(outputs['logits'], dim=-1)
        
        # Decode predictions
        word_ids = inputs['input_ids'][0].cpu().numpy()
        pred_labels = predictions[0].cpu().numpy()
        
        tokens = tokenizer.convert_ids_to_tokens(word_ids)
        
        print("Entities:")
        for i, (token, label_idx) in enumerate(zip(tokens, pred_labels)):
            if token not in ['<s>', '</s>', '<pad>'] and label_idx > 0:
                label = idx_to_label.get(label_idx, 'O')
                if label != 'O':
                    print(f"   {token} → {label}")

if __name__ == "__main__":
    main()