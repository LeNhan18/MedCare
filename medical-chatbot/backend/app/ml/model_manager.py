"""
AI Model Manager for loading and managing ML models
"""
import os
import json
import torch
from transformers import AutoTokenizer, AutoModel, AutoModelForTokenClassification
from typing import Dict, Any, Optional
import pickle
from loguru import logger

from app.config import settings

class ModelManager:
    """Manages AI/ML models for the medical chatbot"""
    
    def __init__(self):
        self.models = {}
        self.tokenizers = {}
        self.loaded = False
        
    async def load_models(self):
        """Load all required models"""
        try:
            logger.info("Loading AI models...")
            
            # Load BERT models for medical NER and intent classification
            await self._load_medical_bert()
            await self._load_phobert_ner()
            await self._load_drug_recommender()
            
            self.loaded = True
            logger.info("✅ All AI models loaded successfully")
            
        except Exception as e:
            logger.error(f"❌ Failed to load AI models: {e}")
            # Load fallback models
            await self._load_fallback_models()
    
    async def _load_medical_bert(self):
        """Load medical BERT for intent classification"""
        try:
            model_path = os.path.join(settings.MODEL_PATH, "medical_bert_best.pth")
            
            if os.path.exists(model_path):
                # Load custom trained model
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                model_state = torch.load(model_path, map_location=device)
                
                # Initialize tokenizer (using PhoBERT for Vietnamese)
                tokenizer = AutoTokenizer.from_pretrained(
                    "vinai/phobert-base-v2",
                    cache_dir=settings.HUGGINGFACE_CACHE
                )
                
                # Initialize model architecture
                model = AutoModel.from_pretrained(
                    "vinai/phobert-base-v2",
                    cache_dir=settings.HUGGINGFACE_CACHE
                )
                
                # Load trained weights
                model.load_state_dict(model_state, strict=False)
                model.eval()
                
                self.models["medical_bert"] = model
                self.tokenizers["medical_bert"] = tokenizer
                
                logger.info("✅ Medical BERT loaded from trained model")
            else:
                # Fallback to pre-trained PhoBERT
                await self._load_phobert_fallback()
                
        except Exception as e:
            logger.warning(f"Failed to load medical BERT: {e}")
            await self._load_phobert_fallback()
    
    async def _load_phobert_ner(self):
        """Load PhoBERT for Named Entity Recognition"""
        try:
            model_path = os.path.join(settings.MODEL_PATH, "phobert_ner_best.pth")
            tokenizer_path = os.path.join(settings.MODEL_PATH, "phobert_ner_tokenizer")
            labels_path = os.path.join(settings.MODEL_PATH, "phobert_ner_labels.json")
            
            if all(os.path.exists(p) for p in [model_path, tokenizer_path, labels_path]):
                # Load custom NER model
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                
                # Load tokenizer
                tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
                
                # Load labels
                with open(labels_path, 'r', encoding='utf-8') as f:
                    labels = json.load(f)
                
                # Load model
                model = AutoModelForTokenClassification.from_pretrained(
                    "vinai/phobert-base-v2",
                    num_labels=len(labels),
                    cache_dir=settings.HUGGINGFACE_CACHE
                )
                
                # Load trained weights
                model_state = torch.load(model_path, map_location=device)
                model.load_state_dict(model_state)
                model.eval()
                
                self.models["phobert_ner"] = model
                self.tokenizers["phobert_ner"] = tokenizer
                self.models["ner_labels"] = labels
                
                logger.info("✅ PhoBERT NER loaded from trained model")
            else:
                logger.warning("PhoBERT NER model files not found, using fallback")
                
        except Exception as e:
            logger.warning(f"Failed to load PhoBERT NER: {e}")
    
    async def _load_drug_recommender(self):
        """Load drug recommendation model"""
        try:
            model_path = os.path.join(settings.MODEL_PATH, "drug_recommender_best.pth")
            encoder_path = os.path.join(settings.MODEL_PATH, "drug_encoder.json")
            
            if os.path.exists(model_path) and os.path.exists(encoder_path):
                # Load drug encoder
                with open(encoder_path, 'r', encoding='utf-8') as f:
                    drug_encoder = json.load(f)
                
                # Load model state
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                model_state = torch.load(model_path, map_location=device)
                
                self.models["drug_recommender"] = model_state
                self.models["drug_encoder"] = drug_encoder
                
                logger.info("✅ Drug recommender loaded")
            else:
                logger.warning("Drug recommender model not found")
                
        except Exception as e:
            logger.warning(f"Failed to load drug recommender: {e}")
    
    async def _load_phobert_fallback(self):
        """Load PhoBERT as fallback for intent classification"""
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                "vinai/phobert-base-v2",
                cache_dir=settings.HUGGINGFACE_CACHE
            )
            model = AutoModel.from_pretrained(
                "vinai/phobert-base-v2",
                cache_dir=settings.HUGGINGFACE_CACHE
            )
            
            self.models["phobert_base"] = model
            self.tokenizers["phobert_base"] = tokenizer
            
            logger.info("✅ PhoBERT base model loaded as fallback")
            
        except Exception as e:
            logger.error(f"Failed to load PhoBERT fallback: {e}")
    
    async def _load_fallback_models(self):
        """Load minimal fallback models"""
        try:
            # Simple rule-based models as last resort
            self.models["fallback_intent"] = self._create_rule_based_intent_classifier()
            self.models["fallback_ner"] = self._create_rule_based_ner()
            
            logger.info("✅ Fallback rule-based models loaded")
            
        except Exception as e:
            logger.error(f"Failed to load fallback models: {e}")
    
    def _create_rule_based_intent_classifier(self) -> Dict[str, Any]:
        """Create rule-based intent classifier"""
        return {
            "symptom_keywords": [
                "đau", "sốt", "ho", "mệt", "chóng mặt", "buồn nôn", "tiêu chảy",
                "táo bón", "khó thở", "đau đầu", "đau bụng", "khó ngủ"
            ],
            "drug_keywords": [
                "thuốc", "dùng thuốc", "uống thuốc", "liều dùng", "tác dụng phụ",
                "paracetamol", "aspirin", "ibuprofen", "amoxicillin"
            ],
            "emergency_keywords": [
                "cấp cứu", "nguy hiểm", "đau ngực", "khó thở nặng", "bất tỉnh",
                "xuất huyết", "đột quỵ", "tim đập nhanh", "co giật"
            ]
        }
    
    def _create_rule_based_ner(self) -> Dict[str, Any]:
        """Create rule-based NER"""
        return {
            "symptoms": [
                "đau đầu", "sốt", "ho", "khó thở", "buồn nôn", "tiêu chảy",
                "đau bụng", "mệt mỏi", "chóng mặt", "mất ngủ"
            ],
            "body_parts": [
                "đầu", "mắt", "tai", "mũi", "miệng", "cổ", "vai", "tay", "ngực",
                "bụng", "lưng", "chân", "tim", "phổi", "gan", "thận"
            ],
            "drugs": [
                "paracetamol", "aspirin", "ibuprofen", "amoxicillin", "vitamin",
                "kháng sinh", "thuốc giảm đau", "thuốc hạ sốt"
            ]
        }
    
    def get_model(self, model_name: str) -> Optional[Any]:
        """Get loaded model by name"""
        return self.models.get(model_name)
    
    def get_tokenizer(self, model_name: str) -> Optional[Any]:
        """Get loaded tokenizer by name"""
        return self.tokenizers.get(model_name)
    
    def is_loaded(self) -> bool:
        """Check if models are loaded"""
        return self.loaded