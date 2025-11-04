#!/usr/bin/env python3
"""
Drug Recommender Model với Deep Learning
Sử dụng BERT + Neural Network để recommend thuốc dựa trên triệu chứng
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import json
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer
from sklearn.metrics import accuracy_score, f1_score, classification_report
from transformers import AutoTokenizer, AutoModel
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Import optimizers
try:
    from transformers import AdamW
except ImportError:
    from torch.optim import AdamW

class DrugRecommenderDataset(Dataset):
    """Dataset cho drug recommendation"""
    
    def __init__(self, symptoms, drugs, tokenizer, drug_encoder, max_length=128):
        self.symptoms = symptoms
        self.drugs = drugs
        self.tokenizer = tokenizer
        self.drug_encoder = drug_encoder
        self.max_length = max_length
        
    def __len__(self):
        return len(self.symptoms)
    
    def __getitem__(self, idx):
        symptom = str(self.symptoms[idx])
        drug = self.drugs[idx]
        
        # Tokenize symptom text
        encoding = self.tokenizer(
            symptom,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        # Encode drug label
        drug_label = self.drug_encoder.transform([drug])[0]
        
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'drug_label': torch.tensor(drug_label, dtype=torch.long)
        }

class BERTDrugRecommender(nn.Module):
    """BERT-based Drug Recommender Model"""
    
    def __init__(self, model_name, num_drugs, dropout=0.3):
        super(BERTDrugRecommender, self).__init__()
        
        self.num_drugs = num_drugs
        
        # Load BERT model (using Vietnamese BERT)
        self.bert = AutoModel.from_pretrained(model_name)
        
        # Additional layers
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(self.bert.config.hidden_size)
        
        # Simpler classifier for small dataset
        self.classifier = nn.Sequential(
            nn.Linear(self.bert.config.hidden_size, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_drugs)
        )
        
        # Attention mechanism for better symptom understanding
        self.attention = nn.MultiheadAttention(
            embed_dim=self.bert.config.hidden_size,
            num_heads=8,
            dropout=dropout,
            batch_first=True
        )
        
    def forward(self, input_ids, attention_mask=None, labels=None):
        # BERT outputs
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # Get sequence output
        sequence_output = outputs.last_hidden_state
        
        # Apply self-attention for better symptom representation
        attended_output, _ = self.attention(
            sequence_output, sequence_output, sequence_output,
            key_padding_mask=attention_mask == 0 if attention_mask is not None else None
        )
        
        # Use [CLS] token representation
        cls_output = attended_output[:, 0, :]
        
        # Layer normalization and dropout
        cls_output = self.layer_norm(cls_output)
        cls_output = self.dropout(cls_output)
        
        # Classification
        logits = self.classifier(cls_output)
        
        loss = None
        if labels is not None:
            # Label smoothing for better generalization
            loss_fct = nn.CrossEntropyLoss(label_smoothing=0.1)
            loss = loss_fct(logits, labels)
        
        return {
            'loss': loss,
            'logits': logits,
            'hidden_states': cls_output
        }

class DrugRecommenderPipeline:
    """Complete Drug Recommendation Pipeline"""
    
    def __init__(self, model_name="vinai/phobert-base"):
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self.drug_encoder = LabelEncoder()
        self.drug_info = {}
        self.symptom_drug_mapping = {}
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        print(f"Loaded tokenizer: {model_name}")
    
    def load_data(self):
        """Load và preprocess dữ liệu thuốc"""
        print("Loading drug data...")
        
        # Load symptom-drug mapping
        try:
            with open('data/symptom_drug_mapping.json', 'r', encoding='utf-8') as f:
                raw_mapping = json.load(f)
            print(f" Loaded {len(raw_mapping)} symptom-drug mappings")
        except Exception as e:
            print(f" Error loading mapping: {e}")
            raw_mapping = []
        
        # Load drugs data với thông tin tiếng Việt - try different encodings
        drugs_df = pd.DataFrame()
        drug_files = [
            'data/drugs_data_translated_full_fixed.csv'

        ]
        
        for drug_file in drug_files:
            if os.path.exists(drug_file):
                try:
                    # Try different encodings
                    for encoding in ['utf-8', 'latin1', 'cp1252', 'iso-8859-1']:
                        try:
                            drugs_df = pd.read_csv(drug_file, encoding=encoding)
                            print(f" Loaded {len(drugs_df)} drug records from {drug_file}")
                            break
                        except UnicodeDecodeError:
                            continue
                    if not drugs_df.empty:
                        break
                except Exception as e:
                    continue
        
        if drugs_df.empty:
            print("ERROR: No drug data loaded!")
            return [], [], []
        
        print(f"Columns: {list(drugs_df.columns[:15])}...")
        
        # Process drug data directly from CSV
        symptoms = []
        drugs = []
        ratings = []
        
        # Mapping medical conditions to common symptoms
        condition_to_symptoms = {
            'Acne': ['mụn trứng cá', 'mụn', 'da bị mụn', 'mụn đầu đen', 'mụn đầu trắng', 'da nhờn', 'lỗ chân lông bị tắc',
                    'acne', 'pimples', 'blackheads', 'whiteheads', 'breakouts', 'oily skin'],
            'Mụn trứng cá': ['mụn trứng cá', 'mụn', 'da bị mụn', 'mụn đầu đen', 'mụn đầu trắng', 'da nhờn'],
            'Pain': ['đau', 'nhức', 'đau nhức', 'pain', 'ache', 'soreness'],
            'Fever': ['sốt', 'nóng sốt', 'fever', 'high temperature'],
            'Headache': ['đau đầu', 'nhức đầu', 'headache', 'migraine'],
            'Cough': ['ho', 'ho khan', 'ho có đờm', 'cough'],
            'Cold': ['cảm lạnh', 'cảm cúm', 'nghẹt mũi', 'cold', 'flu']
        }
        
        processed_count = 0
        
        for idx, row in drugs_df.iterrows():
            try:
                drug_name = str(row.get('drug_name', '')).strip()
                medical_condition = str(row.get('medical_condition', '')).strip()
                medical_condition_vi = str(row.get('medical_condition_vi', medical_condition)).strip()
                rating = row.get('rating', 5.0)
                rx_otc = str(row.get('rx_otc', 'OTC')).strip()
                
                # Skip if invalid data
                if not drug_name or drug_name == 'nan' or not medical_condition or medical_condition == 'nan':
                    continue
                    
                # ONLY include OTC (over-the-counter) drugs for safety
                if rx_otc.upper() != 'OTC':
                    continue
                
                # Use Vietnamese condition if available
                condition = medical_condition_vi if medical_condition_vi and medical_condition_vi != 'nan' else medical_condition
                
                # Get symptoms for this condition
                symptoms_list = []
                
                # Check if condition matches any key
                for key, symptom_list in condition_to_symptoms.items():
                    if key.lower() in condition.lower() or condition.lower() in key.lower():
                        symptoms_list.extend(symptom_list)
                
                # If no match, use condition as symptom
                if not symptoms_list:
                    symptoms_list = [condition.lower()]
                
                # Create entries for each symptom
                for symptom in symptoms_list[:3]:  # Limit to 3 symptoms per drug
                    symptoms.append(symptom)
                    drugs.append(drug_name)
                    
                    try:
                        rating_val = float(rating) if rating and str(rating) != 'nan' else 5.0
                    except:
                        rating_val = 5.0
                    ratings.append(rating_val)
                    processed_count += 1
                
                # Store drug info
                if drug_name not in self.drug_info:
                    self.drug_info[drug_name] = {
                        'condition': condition,
                        'symptoms': symptoms_list,
                        'rating': rating_val,
                        'rx_otc': rx_otc,
                        'drug_class': str(row.get('drug_classes_vi', 'Unknown')).strip()
                    }
                    
            except Exception as e:
                continue
        
        print(f" Processed {processed_count} symptom-drug pairs")
        print(f" Unique drugs: {len(set(drugs))}")
        print(f" Unique symptoms: {len(set(symptoms))}")
        
        # Show sample
        if symptoms:
            print(f"Sample data:")
            for i in range(min(3, len(symptoms))):
                print(f"   {symptoms[i]} -> {drugs[i]} (rating: {ratings[i]})")
        
        return symptoms, drugs, ratings
    
    def create_enhanced_dataset(self, symptoms, drugs, ratings, augment=True):
        """Tạo enhanced dataset với data augmentation"""
        print(" Creating enhanced dataset...")
        
        enhanced_symptoms = []
        enhanced_drugs = []
        enhanced_ratings = []
        
        # Original data
        enhanced_symptoms.extend(symptoms)
        enhanced_drugs.extend(drugs)
        enhanced_ratings.extend(ratings)
        
        if augment:
            print("Applying data augmentation...")
            
            # Augmentation strategies
            augmentation_templates = [
                "Tôi bị {}",
                "Bệnh nhân có triệu chứng {}",
                "Xuất hiện các dấu hiệu {}",
                "Cảm thấy {}",
                "Đang gặp vấn đề về {}",
                "Có các biểu hiện {}",
                "Triệu chứng {} đang diễn ra",
                "Bị ảnh hưởng bởi {}",
                "Gặp phải tình trạng {}",
                "Có dấu hiệu của {}"
            ]
            
            intensity_modifiers = [
                "nhẹ", "vừa phải", "nghiêm trọng", "dữ dội", 
                "dai dẳng", "cấp tính", "mãn tính", "tái phát"
            ]
            
            # Aggressive augmentation for small dataset (10x multiplication)
            for symptom, drug, rating in zip(symptoms, drugs, ratings):
                # Template augmentation (5 samples per original)
                for template in augmentation_templates[:5]:
                    try:
                        augmented = template.format(symptom.lower())
                        enhanced_symptoms.append(augmented)
                        enhanced_drugs.append(drug)
                        enhanced_ratings.append(rating)
                    except:
                        continue
                
                # Intensity modifiers (4 samples per original)
                for modifier in intensity_modifiers[:4]:
                    try:
                        augmented = f"{symptom} {modifier}"
                        enhanced_symptoms.append(augmented)
                        enhanced_drugs.append(drug)
                        enhanced_ratings.append(rating)
                    except:
                        continue
                
                # Combination augmentation (3 more samples)
                try:
                    enhanced_symptoms.append(f"Tôi đang {symptom.lower()}")
                    enhanced_drugs.append(drug)
                    enhanced_ratings.append(rating)
                    
                    enhanced_symptoms.append(f"{symptom.lower()} từ mấy ngày nay")
                    enhanced_drugs.append(drug) 
                    enhanced_ratings.append(rating)
                    
                    enhanced_symptoms.append(f"Bác sĩ ơi, tôi bị {symptom.lower()}")
                    enhanced_drugs.append(drug)
                    enhanced_ratings.append(rating)
                except:
                    pass
        
        print(f" Enhanced dataset: {len(enhanced_symptoms):,} samples (original: {len(symptoms):,})")
        
        return enhanced_symptoms, enhanced_drugs, enhanced_ratings
    
    def prepare_training_data(self, test_size=0.2, val_size=0.1):
        """Prepare training, validation, and test sets"""
        print(" Preparing training data...")
        
        # Load and enhance data
        symptoms, drugs, ratings = self.load_data()
        enhanced_symptoms, enhanced_drugs, enhanced_ratings = self.create_enhanced_dataset(
            symptoms, drugs, ratings, augment=True
        )
        
        # Limit to top drugs only (reduce from 2913 to manageable number)
        drug_counts = pd.Series(enhanced_drugs).value_counts()
        print(f"Total unique drugs: {len(drug_counts)}")
        
        # Keep only top 20 most frequent drugs (for small dataset)
        top_drugs = drug_counts.head(20).index.tolist()
        
        # Filter data to only include top drugs
        filtered_symptoms = []
        filtered_drugs = []
        filtered_ratings = []
        
        for symptom, drug, rating in zip(enhanced_symptoms, enhanced_drugs, enhanced_ratings):
            if drug in top_drugs:
                filtered_symptoms.append(symptom)
                filtered_drugs.append(drug)
                filtered_ratings.append(rating)
        
        print(f"After filtering to top 20 drugs:")
        print(f"  Samples: {len(filtered_symptoms)} (from {len(enhanced_symptoms)})")
        
        # Encode drugs
        self.drug_encoder.fit(filtered_drugs)
        unique_drugs = list(self.drug_encoder.classes_)
        
        print(f"Drug classes: {len(unique_drugs)}")
        print(f"Top drugs by frequency:")
        final_counts = pd.Series(filtered_drugs).value_counts()
        for drug, count in final_counts.head(10).items():
            print(f"   {drug}: {count}")
            
        # Update data
        enhanced_symptoms = filtered_symptoms
        enhanced_drugs = filtered_drugs
        enhanced_ratings = filtered_ratings
        
        # Split data - handle too many unique classes
        drug_counts = pd.Series(enhanced_drugs).value_counts()
        min_samples = drug_counts.min()
        
        print(f"📊 Min samples per drug: {min_samples}")
        
        if min_samples >= 2 and len(unique_drugs) < len(enhanced_drugs) * 0.5:
            print("✅ Using stratified split")
            try:
                X_temp, X_test, y_temp, y_test = train_test_split(
                    enhanced_symptoms, enhanced_drugs,
                    test_size=test_size, random_state=42, stratify=enhanced_drugs
                )
            except ValueError:
                print("⚠️ Stratify failed, using random split")
                X_temp, X_test, y_temp, y_test = train_test_split(
                    enhanced_symptoms, enhanced_drugs,
                    test_size=test_size, random_state=42
                )
        else:
            print("🔄 Using random split (too many unique drugs)")
            X_temp, X_test, y_temp, y_test = train_test_split(
                enhanced_symptoms, enhanced_drugs,
                test_size=test_size, random_state=42
            )
        
        # Second split for validation
        try:
            temp_counts = pd.Series(y_temp).value_counts()
            if temp_counts.min() >= 2:
                X_train, X_val, y_train, y_val = train_test_split(
                    X_temp, y_temp,
                    test_size=val_size/(1-test_size), random_state=42, stratify=y_temp
                )
            else:
                X_train, X_val, y_train, y_val = train_test_split(
                    X_temp, y_temp,
                    test_size=val_size/(1-test_size), random_state=42
                )
        except Exception:
            X_train, X_val, y_train, y_val = train_test_split(
                X_temp, y_temp,
                test_size=val_size/(1-test_size), random_state=42
            )
        
        print(f" Data splits:")
        print(f"   Train: {len(X_train):,} samples")
        print(f"   Validation: {len(X_val):,} samples") 
        print(f"   Test: {len(X_test):,} samples")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def train_model(self, X_train, X_val, y_train, y_val, 
                   epochs=10, batch_size=16, learning_rate=5e-4):
        """Train drug recommender model"""
        print(" Starting drug recommender training...")
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {device}")
        
        # Create datasets
        train_dataset = DrugRecommenderDataset(
            X_train, y_train, self.tokenizer, self.drug_encoder
        )
        val_dataset = DrugRecommenderDataset(
            X_val, y_val, self.tokenizer, self.drug_encoder
        )
        
        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        # Create model
        num_drugs = len(self.drug_encoder.classes_)
        self.model = BERTDrugRecommender(self.model_name, num_drugs, dropout=0.3)
        self.model.to(device)
        
        # Optimizer and scheduler with warmup
        optimizer = AdamW(self.model.parameters(), lr=learning_rate, eps=1e-8, weight_decay=0.01)
        
        total_steps = len(train_loader) * epochs
        warmup_steps = int(0.1 * total_steps)
        
        def lr_lambda(current_step):
            if current_step < warmup_steps:
                return float(current_step) / float(max(1, warmup_steps))
            return max(0.0, float(total_steps - current_step) / float(max(1, total_steps - warmup_steps)))
        
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        
        # Training history
        history = {
            'train_loss': [], 'train_acc': [], 'train_f1': [],
            'val_loss': [], 'val_acc': [], 'val_f1': []
        }
        
        best_val_f1 = 0
        patience = 3
        patience_counter = 0
        
        for epoch in range(epochs):
            print(f"\n Epoch {epoch + 1}/{epochs}")
            print("=" * 60)
            
            # Training
            self.model.train()
            total_train_loss = 0
            train_predictions = []
            train_true_labels = []
            
            train_pbar = tqdm(train_loader, desc="Training")
            for batch in train_pbar:
                # Move to device
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['drug_label'].to(device)
                
                # Zero gradients
                optimizer.zero_grad()
                
                # Forward pass
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                loss = outputs['loss']
                logits = outputs['logits']
                
                # Backward pass
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                
                # Statistics
                total_train_loss += loss.item()
                
                # Predictions for metrics
                predictions = torch.argmax(logits, dim=-1)
                train_predictions.extend(predictions.cpu().numpy())
                train_true_labels.extend(labels.cpu().numpy())
                
                train_pbar.set_postfix({'loss': f'{loss.item():.4f}'})
            
            # Training metrics
            avg_train_loss = total_train_loss / len(train_loader)
            train_acc = accuracy_score(train_true_labels, train_predictions)
            train_f1 = f1_score(train_true_labels, train_predictions, average='weighted', zero_division=0)
            
            # Validation
            self.model.eval()
            total_val_loss = 0
            val_predictions = []
            val_true_labels = []
            
            with torch.no_grad():
                val_pbar = tqdm(val_loader, desc="Validation")
                for batch in val_pbar:
                    input_ids = batch['input_ids'].to(device)
                    attention_mask = batch['attention_mask'].to(device)
                    labels = batch['drug_label'].to(device)
                    
                    outputs = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels
                    )
                    
                    loss = outputs['loss']
                    logits = outputs['logits']
                    
                    total_val_loss += loss.item()
                    
                    predictions = torch.argmax(logits, dim=-1)
                    val_predictions.extend(predictions.cpu().numpy())
                    val_true_labels.extend(labels.cpu().numpy())
                    
                    val_pbar.set_postfix({'loss': f'{loss.item():.4f}'})
            
            # Validation metrics
            avg_val_loss = total_val_loss / len(val_loader)
            val_acc = accuracy_score(val_true_labels, val_predictions)
            val_f1 = f1_score(val_true_labels, val_predictions, average='weighted', zero_division=0)
            
            # Update history
            history['train_loss'].append(avg_train_loss)
            history['train_acc'].append(train_acc)
            history['train_f1'].append(train_f1)
            history['val_loss'].append(avg_val_loss)
            history['val_acc'].append(val_acc)
            history['val_f1'].append(val_f1)
            
            # Print epoch results
            print(f"\n Epoch {epoch + 1} Results:")
            print(f"   Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.4f}, Train F1: {train_f1:.4f}")
            print(f"   Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}")
            
            # Early stopping
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                patience_counter = 0
                
                # Save best model
                os.makedirs("models", exist_ok=True)
                torch.save(self.model.state_dict(), "models/drug_recommender_best.pth")
                print(f" New best validation F1: {val_f1:.4f}")
            else:
                patience_counter += 1
                print(f" Patience: {patience_counter}/{patience}")
                
                if patience_counter >= patience:
                    print(" Early stopping triggered!")
                    break
        
        return history, best_val_f1
    
    def recommend_drugs(self, symptoms_text, top_k=5, confidence_threshold=0.1):
        """Recommend drugs for given symptoms"""
        if self.model is None:
            print("Model not trained yet!")
            return []
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(device)
        self.model.eval()
        
        # Tokenize input
        encoding = self.tokenizer(
            symptoms_text,
            truncation=True,
            padding='max_length',
            max_length=128,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].to(device)
        attention_mask = encoding['attention_mask'].to(device)
        
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs['logits']
            
            # Get probabilities
            probabilities = F.softmax(logits, dim=-1)
            probabilities = probabilities.squeeze().cpu().numpy()
        
        # Get top-k predictions
        top_indices = np.argsort(probabilities)[::-1][:top_k]
        
        recommendations = []
        for idx in top_indices:
            confidence = probabilities[idx]
            if confidence >= confidence_threshold:
                drug_name = self.drug_encoder.inverse_transform([idx])[0]
                
                # Get additional drug info
                drug_details = self.drug_info.get(drug_name, {})
                
                recommendation = {
                    'drug_name': drug_name,
                    'confidence': float(confidence),
                    'rating': drug_details.get('rating', 0),
                    'rx_otc': drug_details.get('rx_otc', 'OTC'),
                    'drug_class': drug_details.get('drug_class', 'Unknown'),
                    'condition': drug_details.get('condition', 'Unknown')
                }
                recommendations.append(recommendation)
        
        return recommendations
    
    def plot_training_metrics(self, history, save_path="visualizations"):
        """Vẽ biểu đồ training metrics"""
        os.makedirs(save_path, exist_ok=True)
        
        epochs = range(1, len(history['train_loss']) + 1)
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # Loss curves
        ax1.plot(epochs, history['train_loss'], 'b-o', label='Training Loss', linewidth=2)
        ax1.plot(epochs, history['val_loss'], 'r-s', label='Validation Loss', linewidth=2)
        ax1.set_title(' Drug Recommender - Loss Curves', fontweight='bold', fontsize=14)
        ax1.set_xlabel('Epochs')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Accuracy curves
        ax2.plot(epochs, history['train_acc'], 'b-o', label='Training Accuracy', linewidth=2)
        ax2.plot(epochs, history['val_acc'], 'r-s', label='Validation Accuracy', linewidth=2)
        ax2.set_title(' Accuracy Curves', fontweight='bold', fontsize=14)
        ax2.set_xlabel('Epochs')
        ax2.set_ylabel('Accuracy')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # F1 Score curves
        ax3.plot(epochs, history['train_f1'], 'b-o', label='Training F1', linewidth=2)
        ax3.plot(epochs, history['val_f1'], 'r-s', label='Validation F1', linewidth=2)
        ax3.set_title(' F1 Score Curves', fontweight='bold', fontsize=14)
        ax3.set_xlabel('Epochs')
        ax3.set_ylabel('F1 Score')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Performance comparison
        final_metrics = {
            'Train Acc': history['train_acc'][-1],
            'Val Acc': history['val_acc'][-1], 
            'Train F1': history['train_f1'][-1],
            'Val F1': history['val_f1'][-1]
        }
        
        metrics_names = list(final_metrics.keys())
        metrics_values = list(final_metrics.values())
        
        bars = ax4.bar(metrics_names, metrics_values, 
                      color=['lightblue', 'lightcoral', 'lightgreen', 'lightyellow'])
        ax4.set_title(' Final Metrics Comparison', fontweight='bold', fontsize=14)
        ax4.set_ylabel('Score')
        ax4.set_ylim(0, 1)
        
        # Add value labels on bars
        for bar, value in zip(bars, metrics_values):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{value:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(f"{save_path}/drug_recommender_metrics.png", dpi=300, bbox_inches='tight')
        plt.show()
        
        # Print summary
        best_val_f1 = max(history['val_f1'])
        best_epoch = history['val_f1'].index(best_val_f1) + 1
        
        print(f"\n Drug Recommender Training Summary:")
        print(f"    Best Validation F1: {best_val_f1:.4f} (Epoch {best_epoch})")
        print(f"    Final Training Accuracy: {history['train_acc'][-1]:.4f}")
        print(f"    Final Validation Accuracy: {history['val_acc'][-1]:.4f}")
        print(f"    Final F1 Gap: {abs(history['train_f1'][-1] - history['val_f1'][-1]):.4f}")

def main():
    """Main training function"""
    print(" Drug Recommender Model Training")
    print(" Vietnamese Medical Drug Recommendation System")
    print("=" * 60)
    
    # Initialize pipeline
    pipeline = DrugRecommenderPipeline("vinai/phobert-base")
    
    # Prepare data
    X_train, X_val, X_test, y_train, y_val, y_test = pipeline.prepare_training_data()
    
    # Train model
    history, best_f1 = pipeline.train_model(
        X_train, X_val, y_train, y_val,
        epochs=15, batch_size=16, learning_rate=2e-5
    )
    
    # Save artifacts
    print("\nSaving model artifacts...")
    
    # Save drug encoder
    with open("models/drug_encoder.json", 'w', encoding='utf-8') as f:
        json.dump({
            'classes': pipeline.drug_encoder.classes_.tolist(),
            'drug_info': pipeline.drug_info
        }, f, ensure_ascii=False, indent=2)
    
    # Save training history
    with open("models/drug_recommender_history.json", 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=2)
    
    # Save tokenizer
    pipeline.tokenizer.save_pretrained("models/drug_recommender_tokenizer")
    
    # Plot metrics
    pipeline.plot_training_metrics(history)
    
    # Test recommendations
    print("\n Testing drug recommendations:")
    test_symptoms = [
        "Tôi bị đau đầu dữ dội và sốt cao",
        "Có triệu chứng ho khan và khó thở",
        "Bị đau bụng và tiêu chảy",
        "Mắt bị đỏ và ngứa nhiều",
        "Có mụn trứng cá và da nhờn"
    ]
    
    for symptom in test_symptoms:
        print(f"\nTriệu chứng: '{symptom}'")
        recommendations = pipeline.recommend_drugs(symptom, top_k=3)
        
        if recommendations:
            print("Khuyến nghị thuốc:")
            for i, rec in enumerate(recommendations, 1):
                print(f"   {i}. {rec['drug_name']} (Confidence: {rec['confidence']:.3f})")
                print(f"      Type: {rec['rx_otc']} | Rating: {rec['rating']} | Class: {rec['drug_class'][:50]}...")
        else:
            print("   Không có khuyến nghị phù hợp")
    
    print(f"\n Drug Recommender training completed!")
    print(f" Best validation F1: {best_f1:.4f}")
    print(f" Model saved to: models/drug_recommender_best.pth")

if __name__ == "__main__":
    main()