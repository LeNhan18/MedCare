#!/usr/bin/env python3
"""
Smart Drug Recommender - Similarity Based
Sử dụng semantic similarity thay vì deep learning cho dataset nhỏ
"""

import pandas as pd
import numpy as np
import json
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

class SmartDrugRecommender:
    def __init__(self):
        self.drug_database = {}
        self.symptom_to_drugs = defaultdict(list)
        self.tfidf_vectorizer = None
        self.symptom_vectors = None
        self.symptom_list = []
        self.keyword_mapping = self._create_keyword_mapping()
        
    def _create_keyword_mapping(self):
        """Tạo mapping từ khóa triệu chứng sang thuốc"""
        return {
            # Đau đầu, sốt
            'đau đầu': ['paracetamol', 'aspirin', 'ibuprofen', 'acetaminophen'],
            'sốt': ['paracetamol', 'aspirin', 'ibuprofen'],
            'nhức đầu': ['paracetamol', 'aspirin', 'ibuprofen'],
            'headache': ['paracetamol', 'aspirin', 'ibuprofen'],
            'fever': ['paracetamol', 'aspirin', 'ibuprofen'],
            
            # Ho, cảm lạnh  
            'ho': ['dextromethorphan', 'guaifenesin', 'codeine'],
            'ho khan': ['dextromethorphan', 'honey'],
            'ho có đờm': ['guaifenesin', 'expectorant'],
            'cough': ['dextromethorphan', 'guaifenesin'],
            'nghẹt mũi': ['pseudoephedrine', 'phenylephrine'],
            'cảm lạnh': ['pseudoephedrine', 'chlorpheniramine'],
            
            # Đau bụng, tiêu hóa
            'đau bụng': ['antacid', 'simethicone', 'loperamide'],
            'tiêu chảy': ['loperamide', 'bismuth subsalicylate'],
            'táo bón': ['fiber', 'docusate', 'bisacodyl'],
            'buồn nôn': ['dimenhydrinate', 'meclizine'],
            'nôn': ['dimenhydrinate', 'ondansetron'],
            
            # Da liễu
            'mụn trứng cá': ['benzoyl peroxide', 'salicylic acid', 'clindamycin'],
            'mụn': ['benzoyl peroxide', 'salicylic acid'],
            'da khô': ['moisturizer', 'petroleum jelly'],
            'ngứa': ['antihistamine', 'calamine', 'hydrocortisone'],
            'phát ban': ['antihistamine', 'hydrocortisone'],
            'acne': ['benzoyl peroxide', 'salicylic acid'],
            
            # Đau nhức
            'đau cơ': ['ibuprofen', 'naproxen', 'acetaminophen'],
            'đau khớp': ['ibuprofen', 'naproxen', 'diclofenac'],
            'đau lưng': ['ibuprofen', 'naproxen', 'acetaminophen'],
            'muscle pain': ['ibuprofen', 'naproxen'],
            
            # Dị ứng
            'dị ứng': ['antihistamine', 'cetirizine', 'loratadine'],
            'ngứa mắt': ['antihistamine', 'eye drops'],
            'chảy nước mũi': ['antihistamine', 'decongestant'],
            'allergy': ['antihistamine', 'cetirizine']
        }
    
    def load_data(self, csv_path="data/drugs_data_translated_full_fixed.csv"):
        """Load và xử lý dữ liệu thuốc"""
        print(f"Loading drug data from: {csv_path}")
        
        try:
            df = pd.read_csv(csv_path, encoding='utf-8')
            print(f"Loaded {len(df)} drug records")
        except Exception as e:
            print(f"Error loading CSV: {e}")
            return False
            
        processed_count = 0
        
        for idx, row in df.iterrows():
            try:
                drug_name = str(row.get('drug_name', '')).strip()
                condition = str(row.get('medical_condition_vi', 
                               row.get('medical_condition', ''))).strip()
                rx_otc = str(row.get('rx_otc', 'OTC')).strip()
                rating = row.get('rating', 5.0)
                drug_class = str(row.get('drug_classes_vi',
                                row.get('drug_classes', ''))).strip()
                
                # Chỉ lấy thuốc OTC
                if rx_otc.upper() != 'OTC':
                    continue
                    
                if not drug_name or drug_name == 'nan' or not condition or condition == 'nan':
                    continue
                
                # Clean và normalize condition
                condition_clean = self._clean_text(condition)
                
                if not condition_clean:
                    continue
                
                # Lưu thông tin thuốc
                if drug_name not in self.drug_database:
                    self.drug_database[drug_name] = {
                        'conditions': [],
                        'rating': float(rating) if str(rating) != 'nan' else 5.0,
                        'rx_otc': rx_otc,
                        'drug_class': drug_class,
                        'keywords': []
                    }
                
                self.drug_database[drug_name]['conditions'].append(condition_clean)
                
                # Tạo mapping symptom -> drugs
                symptoms = self._extract_symptoms(condition_clean)
                for symptom in symptoms:
                    if drug_name not in self.symptom_to_drugs[symptom]:
                        self.symptom_to_drugs[symptom].append(drug_name)
                
                processed_count += 1
                
            except Exception as e:
                continue
        
        print(f"Processed {processed_count} drug entries")
        print(f"Unique drugs: {len(self.drug_database)}")
        print(f"Unique symptoms: {len(self.symptom_to_drugs)}")
        
        # Prepare TF-IDF
        self._prepare_tfidf()
        
        return True
    
    def _clean_text(self, text):
        """Clean và normalize text"""
        if not text or text == 'nan':
            return ""
            
        # Lowercase
        text = text.lower()
        
        # Remove special characters, keep Vietnamese
        text = re.sub(r'[^\w\s\u00C0-\u024F\u1E00-\u1EFF]', ' ', text)
        
        # Remove extra spaces
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def _extract_symptoms(self, condition_text):
        """Trích xuất symptoms từ condition text"""
        symptoms = []
        
        # Thêm toàn bộ text như một symptom
        symptoms.append(condition_text)
        
        # Extract specific keywords
        words = condition_text.split()
        
        # Bigrams và trigrams
        for i in range(len(words)):
            # Single words
            symptoms.append(words[i])
            
            # Bigrams
            if i < len(words) - 1:
                bigram = f"{words[i]} {words[i+1]}"
                symptoms.append(bigram)
            
            # Trigrams  
            if i < len(words) - 2:
                trigram = f"{words[i]} {words[i+1]} {words[i+2]}"
                symptoms.append(trigram)
        
        return list(set(symptoms))  # Remove duplicates
    
    def _prepare_tfidf(self):
        """Chuẩn bị TF-IDF vectorizer"""
        print("Preparing TF-IDF vectors...")
        
        # Collect all symptoms/conditions
        all_conditions = []
        self.symptom_list = []
        
        for drug, info in self.drug_database.items():
            for condition in info['conditions']:
                all_conditions.append(condition)
                self.symptom_list.append(condition)
        
        if not all_conditions:
            print("No conditions found for TF-IDF")
            return
            
        # Create TF-IDF vectors
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=1000,
            ngram_range=(1, 3),
            stop_words=None,  # Keep all words for medical terms
            lowercase=True
        )
        
        self.symptom_vectors = self.tfidf_vectorizer.fit_transform(all_conditions)
        print(f"Created TF-IDF vectors: {self.symptom_vectors.shape}")
    
    def recommend_drugs(self, user_symptom, top_k=5, min_confidence=0.1):
        """Recommend thuốc dựa trên triệu chứng"""
        print(f"Finding recommendations for: '{user_symptom}'")
        
        recommendations = []
        
        # Method 1: Keyword-based matching
        keyword_matches = self._keyword_matching(user_symptom)
        
        # Method 2: TF-IDF similarity
        tfidf_matches = self._tfidf_matching(user_symptom)
        
        # Method 3: Exact substring matching
        substring_matches = self._substring_matching(user_symptom)
        
        # Combine results với weighted scoring
        all_matches = {}
        
        # Keyword matches (weight: 0.4)
        for drug, score in keyword_matches:
            all_matches[drug] = all_matches.get(drug, 0) + score * 0.4
            
        # TF-IDF matches (weight: 0.4) 
        for drug, score in tfidf_matches:
            all_matches[drug] = all_matches.get(drug, 0) + score * 0.4
            
        # Substring matches (weight: 0.2)
        for drug, score in substring_matches:
            all_matches[drug] = all_matches.get(drug, 0) + score * 0.2
        
        # Convert to list và sort
        sorted_matches = sorted(all_matches.items(), key=lambda x: x[1], reverse=True)
        
        # Generate recommendations
        for drug_name, confidence in sorted_matches[:top_k]:
            if confidence >= min_confidence:
                drug_info = self.drug_database.get(drug_name, {})
                
                recommendation = {
                    'drug_name': drug_name,
                    'confidence': round(confidence, 3),
                    'rating': drug_info.get('rating', 0),
                    'rx_otc': drug_info.get('rx_otc', 'OTC'),
                    'drug_class': drug_info.get('drug_class', 'Unknown'),
                    'matching_conditions': drug_info.get('conditions', [])[:2]  # Show 2 conditions
                }
                recommendations.append(recommendation)
        
        return recommendations
    
    def _keyword_matching(self, user_symptom):
        """Matching bằng từ khóa"""
        matches = []
        user_symptom_clean = self._clean_text(user_symptom)
        
        for keywords, drug_list in self.keyword_mapping.items():
            if keywords in user_symptom_clean:
                for drug_generic in drug_list:
                    # Find actual drugs containing this generic name
                    for drug_name, info in self.drug_database.items():
                        if (drug_generic.lower() in drug_name.lower() or 
                            any(drug_generic.lower() in condition.lower() 
                                for condition in info['conditions'])):
                            
                            # Score based on exact match
                            score = 0.8 if keywords == user_symptom_clean else 0.6
                            matches.append((drug_name, score))
        
        return matches
    
    def _tfidf_matching(self, user_symptom):
        """Matching bằng TF-IDF similarity"""
        matches = []
        
        if self.tfidf_vectorizer is None or self.symptom_vectors is None:
            return matches
            
        try:
            user_symptom_clean = self._clean_text(user_symptom)
            user_vector = self.tfidf_vectorizer.transform([user_symptom_clean])
            
            # Calculate cosine similarity
            similarities = cosine_similarity(user_vector, self.symptom_vectors)[0]
            
            # Get top matches
            top_indices = np.argsort(similarities)[::-1][:20]  # Top 20
            
            for idx in top_indices:
                if similarities[idx] > 0.1:  # Minimum similarity threshold
                    condition = self.symptom_list[idx]
                    
                    # Find drugs for this condition
                    for drug_name, info in self.drug_database.items():
                        if condition in info['conditions']:
                            matches.append((drug_name, similarities[idx]))
                            
        except Exception as e:
            print(f"TF-IDF matching error: {e}")
        
        return matches
    
    def _substring_matching(self, user_symptom):
        """Matching bằng substring"""
        matches = []
        user_symptom_clean = self._clean_text(user_symptom)
        user_words = set(user_symptom_clean.split())
        
        for drug_name, info in self.drug_database.items():
            for condition in info['conditions']:
                condition_words = set(condition.split())
                
                # Calculate word overlap
                overlap = len(user_words.intersection(condition_words))
                total_words = len(user_words.union(condition_words))
                
                if total_words > 0:
                    jaccard_score = overlap / total_words
                    if jaccard_score > 0.2:  # Minimum overlap
                        matches.append((drug_name, jaccard_score))
        
        return matches
    
    def save_model(self, path="models/smart_drug_recommender.json"):
        """Lưu model"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        model_data = {
            'drug_database': self.drug_database,
            'symptom_to_drugs': dict(self.symptom_to_drugs),
            'keyword_mapping': self.keyword_mapping
        }
        
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(model_data, f, ensure_ascii=False, indent=2)
        
        print(f"Model saved to: {path}")
    
    def load_model(self, path="models/smart_drug_recommender.json"):
        """Load model"""
        try:
            with open(path, 'r', encoding='utf-8') as f:
                model_data = json.load(f)
            
            self.drug_database = model_data['drug_database']
            self.symptom_to_drugs = defaultdict(list, model_data['symptom_to_drugs'])
            self.keyword_mapping = model_data['keyword_mapping']
            
            print(f"Model loaded from: {path}")
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False

def main():
    """Test Smart Drug Recommender"""
    print("Smart Drug Recommender - Similarity Based")
    print("=" * 60)
    
    # Initialize recommender
    recommender = SmartDrugRecommender()
    
    # Load data
    success = recommender.load_data()
    
    if not success:
        print("Failed to load data")
        return
    
    # Save model
    recommender.save_model()
    
    # Test recommendations
    test_symptoms = [
        "Tôi bị đau đầu dữ dội và sốt cao",
        "Có triệu chứng ho khan và khó thở", 
        "Bị đau bụng và tiêu chảy",
        "Mắt bị đỏ và ngứa nhiều",
        "Có mụn trứng cá và da nhờn",
        "Đau cơ sau khi tập thể dục",
        "Bị dị ứng và chảy nước mũi"
    ]
    
    print("\nTesting drug recommendations:")
    print("=" * 60)
    
    for symptom in test_symptoms:
        print(f"\nTriệu chứng: '{symptom}'")
        recommendations = recommender.recommend_drugs(symptom, top_k=3)
        
        if recommendations:
            for i, rec in enumerate(recommendations, 1):
                print(f"  {i}. {rec['drug_name']}")
                print(f"     Confidence: {rec['confidence']:.3f}")
                print(f"     Rating: {rec['rating']}/10")
                print(f"     Type: {rec['rx_otc']}")
                print(f"     Class: {rec['drug_class']}")
        else:
            print("  Không tìm thấy thuốc phù hợp")
    
    print(f"\nSmart Drug Recommender completed!")
    print(f"Total drugs in database: {len(recommender.drug_database)}")

if __name__ == "__main__":
    main()