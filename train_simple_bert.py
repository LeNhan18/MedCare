#!/usr/bin/env python3
"""
Simple Medical BERT Training - Không cần transformers library phức tạp
Sử dụng TF-IDF + Deep Neural Network thay thế
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import os
import json
import re
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class MedicalTextDataset(Dataset):
    """Dataset cho text classification với TF-IDF features"""
    
    def __init__(self, features, labels):
        self.features = torch.FloatTensor(features.toarray())
        self.labels = torch.LongTensor(labels)
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        return {
            'features': self.features[idx],
            'labels': self.labels[idx]
        }

class SimpleBERTClassifier(nn.Module):
    """Simple Deep Neural Network thay thế BERT"""
    
    def __init__(self, input_size, num_classes, hidden_sizes=[512, 256, 128]):
        super(SimpleBERTClassifier, self).__init__()
        
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_sizes:
            layers.extend([
                nn.Linear(prev_size, hidden_size),
                nn.BatchNorm1d(hidden_size),
                nn.ReLU(),
                nn.Dropout(0.3)
            ])
            prev_size = hidden_size
        
        # Output layer
        layers.append(nn.Linear(prev_size, num_classes))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)

class SimpleMedicalTrainer:
    """Trainer đơn giản cho medical classification"""
    
    def __init__(self, max_features=10000):
        self.max_features = max_features
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"🔧 Device: {self.device}")
        
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 2),
            stop_words=None,
            lowercase=True,
            analyzer='word'
        )
        
        self.label_encoder = LabelEncoder()
        self.model = None
        self.training_history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }
    
    def preprocess_text(self, text):
        """Preprocess Vietnamese text"""
        if not isinstance(text, str):
            return ""
        
        # Lowercase
        text = text.lower().strip()
        
        # Remove quotes
        text = text.strip('"\'')
        
        # Remove special chars but keep Vietnamese
        text = re.sub(r'[^\w\s\u00C0-\u1EF9]', ' ', text)
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text
    
    def load_data(self, combine_multiple=True):
        """Load dataset(s) từ nhiều file"""
        print("📂 Loading medical intent data...")
        
        data_dir = "data"
        possible_files = [
            "medical_intent_dataset_v5_mega_augmented.csv",
            "medical_intent_dataset_v4_balanced.csv",
            "medical_intent_dataset_v2_clean.csv", 
            "medical_intent_training_dataset_5k.csv",
            "medical_intent_training_dataset.csv"
        ]
        
        found_files = []
        for filename in possible_files:
            full_path = os.path.join(data_dir, filename)
            if os.path.exists(full_path):
                found_files.append((full_path, filename))
                print(f"✅ Found: {filename}")
        
        if not found_files:
            raise FileNotFoundError("No dataset found!")
        
        if combine_multiple and len(found_files) > 1:
            print(f"🔄 Combining {len(found_files)} datasets...")
            combined_df = pd.DataFrame()
            
            for file_path, filename in found_files:
                try:
                    df_temp = pd.read_csv(file_path, encoding='utf-8')
                    
                    # Standardize columns
                    if 'text' not in df_temp.columns:
                        if 'query' in df_temp.columns:
                            df_temp['text'] = df_temp['query']
                        elif 'sentence' in df_temp.columns:
                            df_temp['text'] = df_temp['sentence']
                    
                    if 'text' in df_temp.columns and 'intent' in df_temp.columns:
                        df_clean = df_temp[['text', 'intent']].copy()
                        combined_df = pd.concat([combined_df, df_clean], ignore_index=True)
                        print(f"  📊 {filename}: {len(df_clean)} samples")
                
                except Exception as e:
                    print(f"  ⚠️ Error loading {filename}: {e}")
            
            df = combined_df
        else:
            # Use single best file
            df = pd.read_csv(found_files[0][0], encoding='utf-8')
        
        print(f"📊 Total loaded: {len(df)} samples")
        
        # Clean data
        df['text'] = df['text'].astype(str).apply(self.preprocess_text)
        df = df[df['text'].str.len() > 3]
        df = df.dropna(subset=['text', 'intent'])
        df = df.drop_duplicates(subset=['text'], keep='first')
        
        print(f"✅ After cleaning: {len(df)} samples")
        
        # Show distribution
        print("\n📊 Intent distribution:")
        intent_counts = df['intent'].value_counts()
        for intent, count in intent_counts.items():
            percentage = (count / len(df)) * 100
            print(f"  {intent}: {count} ({percentage:.1f}%)")
        
        return df
    
    def prepare_features(self, df):
        """Prepare TF-IDF features"""
        print("\n🔧 Preparing TF-IDF features...")
        
        texts = df['text'].values
        labels = df['intent'].values
        
        # Fit TF-IDF vectorizer
        X = self.vectorizer.fit_transform(texts)
        print(f"📊 TF-IDF shape: {X.shape}")
        
        # Encode labels
        y = self.label_encoder.fit_transform(labels)
        print(f"🏷️ Classes: {len(self.label_encoder.classes_)}")
        
        return X, y
    
    def create_model(self, input_size, num_classes):
        """Create neural network model"""
        print(f"\n🏗️ Creating model: {input_size} -> {num_classes}")
        
        self.model = SimpleBERTClassifier(
            input_size=input_size,
            num_classes=num_classes,
            hidden_sizes=[512, 256, 128]
        )
        
        self.model.to(self.device)
        
        # Model info
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"📈 Total parameters: {total_params:,}")
        
        return self.model
    
    def train_epoch(self, model, dataloader, optimizer, criterion):
        """Train one epoch"""
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        progress_bar = tqdm(dataloader, desc="Training")
        
        for batch in progress_bar:
            features = batch['features'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            optimizer.zero_grad()
            
            outputs = model(features)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # Update progress
            accuracy = correct / total
            progress_bar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{accuracy:.4f}'
            })
        
        avg_loss = total_loss / len(dataloader)
        avg_acc = correct / total
        
        return avg_loss, avg_acc
    
    def validate_epoch(self, model, dataloader, criterion):
        """Validate one epoch"""
        model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Validation"):
                features = batch['features'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = model(features)
                loss = criterion(outputs, labels)
                
                total_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        avg_loss = total_loss / len(dataloader)
        avg_acc = correct / total
        
        return avg_loss, avg_acc
    
    def train(self, X, y, epochs=20, batch_size=32, learning_rate=0.001, test_size=0.2):
        """Train the model"""
        print(f"\n🚀 Training for {epochs} epochs...")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        # Create datasets
        train_dataset = MedicalTextDataset(X_train, y_train)
        test_dataset = MedicalTextDataset(X_test, y_test)
        
        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        # Create model
        input_size = X.shape[1]
        num_classes = len(np.unique(y))
        model = self.create_model(input_size, num_classes)
        
        # Loss and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.8)
        
        # Training loop
        best_val_acc = 0
        patience = 5
        patience_counter = 0
        
        for epoch in range(epochs):
            print(f"\n📅 Epoch {epoch+1}/{epochs}")
            print("-" * 40)
            
            # Train
            train_loss, train_acc = self.train_epoch(model, train_loader, optimizer, criterion)
            
            # Validate  
            val_loss, val_acc = self.validate_epoch(model, test_loader, criterion)
            
            # Update scheduler
            scheduler.step()
            
            # Save history
            self.training_history['train_loss'].append(train_loss)
            self.training_history['train_acc'].append(train_acc)
            self.training_history['val_loss'].append(val_loss)
            self.training_history['val_acc'].append(val_acc)
            
            print(f"Train - Loss: {train_loss:.4f}, Acc: {train_acc:.4f}")
            print(f"Val   - Loss: {val_loss:.4f}, Acc: {val_acc:.4f}")
            
            # Early stopping
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                self.save_model("models/simple_bert_best.pth")
                print(f"✅ New best accuracy: {val_acc:.4f}")
            else:
                patience_counter += 1
                
                if patience_counter >= patience:
                    print(f"🛑 Early stopping at epoch {epoch+1}")
                    break
        
        print(f"\n🎉 Training completed! Best accuracy: {best_val_acc:.4f}")
        return best_val_acc
    
    def evaluate_detailed(self, X_test, y_test):
        """Detailed evaluation"""
        print("\n🧪 Detailed evaluation...")
        
        test_dataset = MedicalTextDataset(X_test, y_test)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
        
        self.model.eval()
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for batch in test_loader:
                features = batch['features'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(features)
                _, predicted = torch.max(outputs, 1)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # Classification report
        class_names = self.label_encoder.classes_
        report = classification_report(
            all_labels, all_predictions,
            target_names=class_names,
            digits=4
        )
        
        print("📋 Classification Report:")
        print(report)
        
        # Confusion matrix
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(all_labels, all_predictions)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix - Simple Medical Classifier')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        os.makedirs('plots', exist_ok=True)
        plt.savefig('plots/confusion_matrix_simple.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        accuracy = accuracy_score(all_labels, all_predictions)
        return accuracy
    
    def plot_training_curves(self):
        """Plot training curves"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Loss
        ax1.plot(self.training_history['train_loss'], label='Train Loss')
        ax1.plot(self.training_history['val_loss'], label='Val Loss')
        ax1.set_title('Training Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Accuracy
        ax2.plot(self.training_history['train_acc'], label='Train Acc')
        ax2.plot(self.training_history['val_acc'], label='Val Acc')
        ax2.set_title('Training Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        os.makedirs('plots', exist_ok=True)
        plt.savefig('plots/training_curves_simple.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_model(self, path):
        """Save model"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        model_data = {
            'model_state_dict': self.model.state_dict(),
            'vectorizer': self.vectorizer,
            'label_encoder': self.label_encoder,
            'max_features': self.max_features,
            'class_names': self.label_encoder.classes_.tolist(),
            'training_history': self.training_history,
            'timestamp': datetime.now().isoformat()
        }
        
        torch.save(model_data, path)
        print(f"💾 Model saved: {path}")
    
    def predict(self, text):
        """Predict single text"""
        if self.model is None:
            raise ValueError("Model not trained!")
        
        # Preprocess
        text = self.preprocess_text(text)
        
        # Vectorize
        X = self.vectorizer.transform([text])
        features = torch.FloatTensor(X.toarray()).to(self.device)
        
        # Predict
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(features)
            probabilities = torch.softmax(outputs, dim=1)
            predicted_class = torch.argmax(probabilities, dim=1)
        
        # Convert to label
        predicted_intent = self.label_encoder.inverse_transform([predicted_class.cpu().numpy()[0]])[0]
        confidence = probabilities.max().item()
        
        return predicted_intent, confidence

def main():
    """Main training function"""
    print("🏥 Simple Medical BERT Training")
    print("=" * 50)
    
    # Initialize trainer
    trainer = SimpleMedicalTrainer(max_features=10000)
    
    # Load data
    df = trainer.load_data(combine_multiple=True)
    
    # Prepare features
    X, y = trainer.prepare_features(df)
    
    # Train model
    best_acc = trainer.train(
        X, y, 
        epochs=25,
        batch_size=32,
        learning_rate=0.001,
        test_size=0.2
    )
    
    # Plot training curves
    trainer.plot_training_curves()
    
    # Save final model
    trainer.save_model("models/simple_bert_final.pth")
    
    print(f"\n🎉 Training completed!")
    print(f"📊 Best accuracy: {best_acc:.4f}")
    
    # Quick test
    print("\n🧪 Quick test:")
    test_cases = [
        "Tôi bị đau đầu dữ dội",
        "Paracetamol có tác dụng phụ gì?",
        "Cấp cứu! Đau ngực không thở được",
        "Xin chào bác sĩ"
    ]
    
    for text in test_cases:
        intent, conf = trainer.predict(text)
        print(f"'{text}' → {intent} ({conf:.3f})")

if __name__ == "__main__":
    main()