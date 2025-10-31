#!/usr/bin/env python3
"""
Medical Intent Classification với BERT Model
Train BERT cho Vietnamese medical text classification
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer, 
    AutoModel, 
    AutoConfig,
    get_linear_schedule_with_warmup
)

# Import AdamW với fallback
try:
    from transformers import AdamW
except ImportError:
    try:
        from torch.optim import AdamW
    except ImportError:
        from torch.optim import Adam as AdamW
        print("⚠️ Using Adam instead of AdamW")
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import json
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class MedicalIntentDataset(Dataset):
    """Dataset class for medical intent data"""
    
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        # Tokenize text
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

class MedicalBERTClassifier(nn.Module):
    """BERT-based Medical Intent Classifier"""
    
    def __init__(self, model_name, num_classes, dropout=0.3):
        super(MedicalBERTClassifier, self).__init__()
        
        self.bert = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_classes)
        
        # Freeze first few layers của BERT để tránh overfitting
        for param in self.bert.embeddings.parameters():
            param.requires_grad = False
            
        # Chỉ fine-tune last 4 layers
        for layer in self.bert.encoder.layer[:8]:
            for param in layer.parameters():
                param.requires_grad = False
    
    def forward(self, input_ids, attention_mask):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # Use [CLS] token representation
        pooled_output = outputs.pooler_output
        output = self.dropout(pooled_output)
        return self.classifier(output)

class MedicalBERTTrainer:
    """Trainer class for Medical BERT model"""
    
    def __init__(self, model_name='vinai/phobert-base', max_length=128):
        """
        Initialize BERT trainer
        
        Args:
            model_name: Pre-trained model name (PhoBERT for Vietnamese)
            max_length: Maximum sequence length
        """
        self.model_name = model_name
        self.max_length = max_length
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"🔧 Using device: {self.device}")
        print(f"🤖 Model: {model_name}")
        
        # Initialize tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Add special tokens if needed
        special_tokens = ['[SYMPTOM]', '[DRUG]', '[EMERGENCY]']
        self.tokenizer.add_tokens(special_tokens)
        
        self.model = None
        self.label_encoder = LabelEncoder()
        self.training_history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }
    
    def load_data(self, csv_path=None):
        """Load and preprocess medical intent data"""
        print("📂 Loading medical intent data...")
        
        if csv_path is None:
            # Auto-detect best available dataset
            data_dir = "data"
            possible_files = [
                "medical_intent_dataset_v5_mega_augmented.csv"

            ]
            
            csv_path = None
            for filename in possible_files:
                full_path = os.path.join(data_dir, filename)
                if os.path.exists(full_path):
                    csv_path = full_path
                    print(f"✅ Found dataset: {filename}")
                    break
            
            if csv_path is None:
                raise FileNotFoundError("No suitable dataset found!")
        
        # Load CSV
        df = pd.read_csv(csv_path, encoding='utf-8')
        print(f"📊 Loaded {len(df)} samples")
        
        # Clean text column
        df['text'] = df['text'].astype(str).str.strip().str.strip('"')
        
        # Remove empty or very short texts
        df = df[df['text'].str.len() > 3]
        
        # Remove duplicates
        df = df.drop_duplicates(subset=['text'], keep='first')
        print(f"🧹 After cleaning: {len(df)} samples")
        
        # Show distribution
        print("\n📊 Intent distribution:")
        intent_counts = df['intent'].value_counts()
        for intent, count in intent_counts.items():
            print(f"  {intent}: {count}")
        
        return df
    
    def prepare_data(self, df, test_size=0.2, val_size=0.1):
        """Prepare train/val/test datasets"""
        print("\n🔄 Preparing datasets...")
        
        # Encode labels
        labels = self.label_encoder.fit_transform(df['intent'])
        texts = df['text'].values
        
        # Split data: train/temp -> train/val/test
        X_train, X_temp, y_train, y_temp = train_test_split(
            texts, labels, test_size=test_size + val_size, 
            random_state=42, stratify=labels
        )
        
        # Split temp into val and test
        val_ratio = val_size / (test_size + val_size)
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=1-val_ratio,
            random_state=42, stratify=y_temp
        )
        
        print(f"📊 Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
        
        # Create datasets
        train_dataset = MedicalIntentDataset(X_train, y_train, self.tokenizer, self.max_length)
        val_dataset = MedicalIntentDataset(X_val, y_val, self.tokenizer, self.max_length)
        test_dataset = MedicalIntentDataset(X_test, y_test, self.tokenizer, self.max_length)
        
        return train_dataset, val_dataset, test_dataset
    
    def create_model(self, num_classes):
        """Create BERT model"""
        print(f"\n🏗️ Creating BERT model with {num_classes} classes...")
        
        self.model = MedicalBERTClassifier(
            model_name=self.model_name,
            num_classes=num_classes,
            dropout=0.3
        )
        
        # Resize token embeddings for new tokens
        self.model.bert.resize_token_embeddings(len(self.tokenizer))
        
        self.model.to(self.device)
        
        # Model info
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        print(f"📈 Total parameters: {total_params:,}")
        print(f"🎯 Trainable parameters: {trainable_params:,}")
        print(f"🔒 Frozen parameters: {total_params - trainable_params:,}")
        
        return self.model
    
    def train_epoch(self, model, dataloader, optimizer, scheduler, criterion):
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
            
            outputs = model(input_ids, attention_mask)
            loss = criterion(outputs, labels)
            
            loss.backward()
            
            # Gradient clipping để tránh exploding gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            scheduler.step()
            
            # Statistics
            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            correct_predictions += (predicted == labels).sum().item()
            total_predictions += labels.size(0)
            
            # Update progress bar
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
                loss = criterion(outputs, labels)
                
                total_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                correct_predictions += (predicted == labels).sum().item()
                total_predictions += labels.size(0)
        
        avg_loss = total_loss / len(dataloader)
        avg_acc = correct_predictions / total_predictions
        
        return avg_loss, avg_acc
    
    def train(self, train_dataset, val_dataset, epochs=5, batch_size=16, learning_rate=2e-5):
        """Train the BERT model"""
        print(f"\n🚀 Starting training for {epochs} epochs...")
        
        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        # Loss function
        criterion = nn.CrossEntropyLoss()
        
        # Optimizer với weight decay - Compatible version
        try:
            optimizer = AdamW(
                self.model.parameters(),
                lr=learning_rate,
                weight_decay=0.01,
                eps=1e-8
            )
            print(f"✅ Using AdamW optimizer")
        except Exception as e:
            print(f"⚠️ AdamW failed: {e}")
            print("   Falling back to Adam optimizer")
            optimizer = torch.optim.Adam(
                self.model.parameters(),
                lr=learning_rate,
                weight_decay=0.01,
                eps=1e-8
            )
        
        # Learning rate scheduler - Compatible version
        total_steps = len(train_loader) * epochs
        try:
            scheduler = get_linear_schedule_with_warmup(
                optimizer,
                num_warmup_steps=int(total_steps * 0.1),
                num_training_steps=total_steps
            )
            print(f"✅ Using linear warmup scheduler")
        except Exception as e:
            print(f"⚠️ Scheduler failed: {e}")
            print("   Using simple step scheduler")
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer, step_size=2, gamma=0.8
            )
        
        best_val_acc = 0
        patience = 3
        patience_counter = 0
        
        for epoch in range(epochs):
            print(f"\n📅 Epoch {epoch + 1}/{epochs}")
            print("-" * 50)
            
            # Train
            train_loss, train_acc = self.train_epoch(
                self.model, train_loader, optimizer, scheduler, criterion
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
                # Save best model
                self.save_model(f"models/medical_bert_best.pth")
                print(f"✅ New best validation accuracy: {val_acc:.4f}")
            else:
                patience_counter += 1
                print(f"⏳ Patience: {patience_counter}/{patience}")
                
                if patience_counter >= patience:
                    print("🛑 Early stopping triggered!")
                    break
        
        print(f"\n🎉 Training completed! Best validation accuracy: {best_val_acc:.4f}")
        return best_val_acc
    
    def evaluate(self, test_dataset, batch_size=16):
        """Evaluate model on test set"""
        print("\n🧪 Evaluating on test set...")
        
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        self.model.eval()
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for batch in tqdm(test_loader, desc="Testing"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(input_ids, attention_mask)
                _, predicted = torch.max(outputs, 1)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # Calculate metrics
        accuracy = accuracy_score(all_labels, all_predictions)
        
        # Get class names
        class_names = self.label_encoder.classes_
        
        print(f"\n📊 Test Results:")
        print(f"🎯 Accuracy: {accuracy:.4f}")
        
        # Classification report
        report = classification_report(
            all_labels, all_predictions,
            target_names=class_names,
            digits=4
        )
        print("\n📋 Classification Report:")
        print(report)
        
        # Confusion matrix
        cm = confusion_matrix(all_labels, all_predictions)
        self.plot_confusion_matrix(cm, class_names)
        
        return accuracy, all_predictions, all_labels
    
    def plot_confusion_matrix(self, cm, class_names):
        """Plot confusion matrix"""
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names
        )
        plt.title('Confusion Matrix - Medical BERT')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        # Save plot
        os.makedirs('plots', exist_ok=True)
        plt.savefig('plots/confusion_matrix_bert.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_training_history(self):
        """Plot training curves"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Loss curve
        ax1.plot(self.training_history['train_loss'], label='Train Loss', color='blue')
        ax1.plot(self.training_history['val_loss'], label='Val Loss', color='red')
        ax1.set_title('Training and Validation Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Accuracy curve
        ax2.plot(self.training_history['train_acc'], label='Train Acc', color='blue')
        ax2.plot(self.training_history['val_acc'], label='Val Acc', color='red')
        ax2.set_title('Training and Validation Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        
        # Save plot
        os.makedirs('plots', exist_ok=True)
        plt.savefig('plots/training_curves_bert.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_model(self, path):
        """Save trained model"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        model_data = {
            'model_state_dict': self.model.state_dict(),
            'label_encoder': self.label_encoder,
            'model_name': self.model_name,
            'max_length': self.max_length,
            'num_classes': len(self.label_encoder.classes_),
            'class_names': self.label_encoder.classes_.tolist(),
            'training_history': self.training_history,
            'timestamp': datetime.now().isoformat()
        }
        
        torch.save(model_data, path)
        print(f"💾 Model saved to: {path}")
    
    def load_model(self, path):
        """Load trained model"""
        model_data = torch.load(path, map_location=self.device)
        
        # Recreate model
        num_classes = model_data['num_classes']
        self.model = MedicalBERTClassifier(
            model_name=self.model_name,
            num_classes=num_classes
        )
        self.model.load_state_dict(model_data['model_state_dict'])
        self.model.to(self.device)
        
        # Load other components
        self.label_encoder = model_data['label_encoder']
        self.max_length = model_data['max_length']
        self.training_history = model_data.get('training_history', {})
        
        print(f"✅ Model loaded from: {path}")
        print(f"📅 Trained at: {model_data.get('timestamp', 'Unknown')}")
    
    def predict(self, text):
        """Predict intent for single text"""
        self.model.eval()
        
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
        
        with torch.no_grad():
            outputs = self.model(input_ids, attention_mask)
            probabilities = torch.softmax(outputs, dim=1)
            predicted_class = torch.argmax(probabilities, dim=1)
        
        # Convert to label
        predicted_intent = self.label_encoder.inverse_transform([predicted_class.cpu().numpy()[0]])[0]
        confidence = probabilities.max().item()
        
        return predicted_intent, confidence

def main():
    """Main training script"""
    print("🏥 Medical BERT Training - Vietnamese Intent Classification")
    print("=" * 60)
    
    # Initialize trainer
    trainer = MedicalBERTTrainer(
        model_name='vinai/phobert-base',  # Vietnamese BERT
        max_length=128
    )
    
    # Load data
    df = trainer.load_data()
    
    # Prepare datasets
    train_dataset, val_dataset, test_dataset = trainer.prepare_data(df)
    
    # Create model
    num_classes = len(trainer.label_encoder.classes_)
    model = trainer.create_model(num_classes)
    
    # Train model
    best_acc = trainer.train(
        train_dataset, val_dataset,
        epochs=10,
        batch_size=16,
        learning_rate=2e-5
    )
    
    # Evaluate
    test_acc, _, _ = trainer.evaluate(test_dataset)
    
    # Plot results
    trainer.plot_training_history()
    
    # Save final model
    trainer.save_model("models/medical_bert_final.pth")
    
    print(f"\n🎉 Training completed!")
    print(f"📊 Best validation accuracy: {best_acc:.4f}")
    print(f"🧪 Test accuracy: {test_acc:.4f}")
    
    # Quick test
    print("\n🧪 Quick test examples:")
    test_texts = [
        "Tôi bị đau đầu dữ dội",
        "Paracetamol có tác dụng phụ gì không?",
        "Cấp cứu! Đau ngực không thể thở",
        "Xin chào bác sĩ"
    ]
    
    for text in test_texts:
        intent, confidence = trainer.predict(text)
        print(f"'{text}' → {intent} ({confidence:.3f})")

if __name__ == "__main__":
    main()