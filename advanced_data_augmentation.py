#!/usr/bin/env python3
"""
Advanced Data Augmentation for Medical Intent Dataset
Tăng cường dữ liệu thông minh dựa trên patterns từ dataset gốc
"""

import pandas as pd
import numpy as np
import random
import re
from typing import List, Dict, Set, Tuple
from collections import defaultdict
from difflib import SequenceMatcher
import json

class MedicalDataAugmenter:
    def __init__(self):
        # Patterns từ dataset thực tế
        self.drug_names = [
            'paracetamol', 'aspirin', 'ibuprofen', 'amoxicillin', 'omeprazole',
            'metformin', 'atorvastatin', 'lisinopril', 'amlodipine', 'furosemide',
            'prednisone', 'tramadol', 'gabapentin', 'simvastatin', 'losartan',
            'warfarin', 'insulin', 'morphine', 'diazepam', 'codeine'
        ]
        
        self.symptoms = [
            'đau đầu', 'đau bụng', 'sốt', 'ho', 'khó thở', 'chóng mặt',
            'buồn nôn', 'tiêu chảy', 'táo bón', 'mệt mỏi', 'mất ngủ',
            'đau ngực', 'đau lưng', 'đau khớp', 'ngứa', 'phát ban',
            'sưng tấy', 'ho có đờm', 'nghẹt mũi', 'đau họng', 'ợ hơi'
        ]
        
        self.body_parts = [
            'đầu', 'mắt', 'tai', 'mũi', 'miệng', 'cổ', 'vai', 'tay', 'ngực',
            'bụng', 'lưng', 'chân', 'tim', 'phổi', 'gan', 'thận', 'dạ dày',
            'ruột', 'da', 'xương', 'cơ', 'khớp'
        ]
        
        self.time_expressions = [
            'hôm qua', 'hôm nay', 'tuần này', 'tháng này', 'mấy ngày nay',
            'từ sáng', 'từ tối qua', 'suốt đêm', 'cả tuần', 'lâu rồi',
            'gần đây', 'vừa rồi', 'một lúc nay', 'thời gian gần đây'
        ]
        
        self.severity_words = [
            'nhẹ', 'vừa phải', 'nặng', 'dữ dội', 'khủng khiếp', 'chút ít',
            'nhiều', 'liên tục', 'thỉnh thoảng', 'thường xuyên'
        ]
        
        self.question_starters = [
            'Tôi', 'Em', 'Anh ấy', 'Chị ấy', 'Bà', 'Ông', 'Con tôi',
            'Mẹ tôi', 'Bố tôi', 'Vợ tôi', 'Chồng tôi', 'Bạn tôi'
        ]
        
        # Sentence transformations
        self.transformations = {
            'paraphrase': [
                ('có thể', 'được không'),
                ('làm sao', 'thế nào'),
                ('như thế nào', 'ra sao'),
                ('có nên', 'nên'),
                ('có an toàn không', 'an toàn không'),
                ('có tác dụng gì', 'dùng để làm gì'),
                ('bị', 'mắc phải'),
                ('đau', 'nhức'),
                ('uống thuốc', 'dùng thuốc'),
                ('tác dụng phụ', 'tác hại'),
            ],
            'formal_informal': [
                ('tôi', 'em'),
                ('bạn', 'anh'),
                ('xin chào', 'chào'),
                ('làm ơn', 'giúp'),
                ('cảm ơn', 'thanks'),
            ]
        }

    def load_dataset(self, file_path: str) -> pd.DataFrame:
        """Load dataset hiện tại"""
        df = pd.read_csv(file_path, encoding='utf-8')
        print(f"📂 Loaded {len(df)} samples")
        return df

    def analyze_patterns(self, df: pd.DataFrame) -> Dict:
        """Phân tích patterns từ dataset gốc"""
        patterns = defaultdict(list)
        
        for intent in df['intent'].unique():
            intent_data = df[df['intent'] == intent]
            
            # Lấy các mẫu câu cho mỗi intent
            for text in intent_data['text'].values[:20]:  # Lấy 20 mẫu đại diện
                patterns[intent].append(text.strip('"'))
        
        return dict(patterns)

    def extract_templates(self, texts: List[str]) -> List[str]:
        """Trích xuất templates từ các câu mẫu"""
        templates = []
        
        for text in texts:
            # Thay thế tên thuốc bằng placeholder
            template = text
            for drug in self.drug_names:
                if drug.lower() in template.lower():
                    template = re.sub(rf'\b{drug}\b', '{drug}', template, flags=re.IGNORECASE)
            
            # Thay thế triệu chứng
            for symptom in self.symptoms:
                if symptom in template:
                    template = template.replace(symptom, '{symptom}')
            
            # Thay thế bộ phận cơ thể
            for part in self.body_parts:
                if part in template:
                    template = template.replace(part, '{body_part}')
            
            if '{' in template:
                templates.append(template)
        
        return list(set(templates))  # Remove duplicates

    def generate_from_templates(self, templates: List[str], count: int) -> List[str]:
        """Tạo câu mới từ templates"""
        generated = []
        
        for _ in range(count):
            template = random.choice(templates)
            
            # Fill placeholders
            filled = template
            filled = filled.replace('{drug}', random.choice(self.drug_names))
            filled = filled.replace('{symptom}', random.choice(self.symptoms))
            filled = filled.replace('{body_part}', random.choice(self.body_parts))
            
            if filled not in generated:
                generated.append(filled)
        
        return generated

    def apply_transformations(self, text: str) -> List[str]:
        """Áp dụng các biến đổi ngữ pháp"""
        variations = [text]
        
        # Paraphrasing
        for original, replacement in self.transformations['paraphrase']:
            if original in text:
                new_text = text.replace(original, replacement)
                if new_text != text:
                    variations.append(new_text)
        
        # Formal/Informal
        for original, replacement in self.transformations['formal_informal']:
            if original in text:
                new_text = text.replace(original, replacement)
                if new_text != text:
                    variations.append(new_text)
        
        return variations

    def add_context_variations(self, text: str) -> List[str]:
        """Thêm biến thể ngữ cảnh"""
        variations = [text]
        
        # Thêm thời gian
        if not any(time_expr in text for time_expr in self.time_expressions):
            time_expr = random.choice(self.time_expressions)
            variations.append(f"{time_expr} {text.lower()}")
            variations.append(f"{text} {time_expr}")
        
        # Thêm mức độ nghiêm trọng
        if not any(severity in text for severity in self.severity_words):
            severity = random.choice(self.severity_words)
            if 'đau' in text:
                variations.append(text.replace('đau', f'đau {severity}'))
        
        # Thay đổi chủ ngữ
        starter = random.choice(self.question_starters)
        if text.startswith('Tôi'):
            variations.append(text.replace('Tôi', starter, 1))
        elif text.startswith('Em'):
            variations.append(text.replace('Em', starter, 1))
        
        return variations

    def generate_negative_samples(self, count: int) -> List[Dict]:
        """Tạo negative samples cho intent 'unknown'"""
        negative_templates = [
            "Thời tiết hôm nay thế nào?",
            "Bóng đá Việt Nam có hay không?",
            "Giá vàng hôm nay bao nhiêu?",
            "Chứng khoán có tăng không?",
            "Phim hay gì tuần này?",
            "Nhà hàng ngon ở đâu?",
            "Du lịch Đà Lạt mấy ngày?",
            "Học tiếng Anh ở đâu tốt?",
            "Mua xe máy loại nào?",
            "Công việc IT có khó không?",
            "abcdefg xyz 123",
            "!@#$%^&*()",
            "lalala nanana",
            "random text here",
            "blah blah blah"
        ]
        
        samples = []
        for _ in range(count):
            template = random.choice(negative_templates)
            samples.append({
                'text': f'"{template}"',
                'intent': 'unknown',
                'category': 'không_xác_định',
                'confidence': 1.0
            })
        
        return samples

    def augment_intent_data(self, intent_data: pd.DataFrame, target_count: int) -> List[Dict]:
        """Tăng cường dữ liệu cho một intent cụ thể"""
        intent = intent_data['intent'].iloc[0]
        current_texts = intent_data['text'].tolist()
        
        # Loại bỏ quotes
        clean_texts = [t.strip('"') for t in current_texts]
        
        augmented = []
        
        # 1. Extract templates và generate từ templates
        templates = self.extract_templates(clean_texts)
        if templates:
            template_generated = self.generate_from_templates(templates, target_count // 3)
            for text in template_generated:
                augmented.append({
                    'text': f'"{text}"',
                    'intent': intent,
                    'category': intent_data['category'].iloc[0],
                    'confidence': 1.0
                })
        
        # 2. Apply transformations to existing texts
        for text in clean_texts[:10]:  # Chỉ lấy 10 mẫu để tránh quá nhiều
            variations = self.apply_transformations(text)
            for var in variations[1:]:  # Skip original
                if len(augmented) < target_count:
                    augmented.append({
                        'text': f'"{var}"',
                        'intent': intent,
                        'category': intent_data['category'].iloc[0],
                        'confidence': 1.0
                    })
        
        # 3. Add context variations
        for text in clean_texts[:10]:
            context_vars = self.add_context_variations(text)
            for var in context_vars[1:]:  # Skip original
                if len(augmented) < target_count:
                    augmented.append({
                        'text': f'"{var}"',
                        'intent': intent,
                        'category': intent_data['category'].iloc[0],
                        'confidence': 1.0
                    })
        
        # 4. Special handling for 'unknown' intent
        if intent == 'unknown' and len(augmented) < target_count:
            negative_samples = self.generate_negative_samples(target_count - len(augmented))
            augmented.extend(negative_samples)
        
        return augmented[:target_count]

    def remove_duplicates(self, data: List[Dict], similarity_threshold: float = 0.85) -> List[Dict]:
        """Loại bỏ trùng lặp và tương tự - SIÊU CHẶT CHẼ"""
        unique_data = []
        seen_texts = set()
        seen_normalized = set()
        
        print(f"\n🧹 Removing duplicates from {len(data)} samples...")
        
        for i, item in enumerate(data):
            if i % 1000 == 0:
                print(f"  Processed {i}/{len(data)} samples...")
                
            original_text = item['text']
            
            # Normalize text for comparison
            normalized_text = self._normalize_text_for_comparison(original_text)
            
            # Check exact normalized duplicate
            if normalized_text in seen_normalized:
                continue
            
            # Check exact original duplicate
            if original_text.lower().strip() in seen_texts:
                continue
            
            # Check semantic similarity
            is_similar = False
            for seen_norm in seen_normalized:
                # Fast length check first
                len_diff = abs(len(normalized_text) - len(seen_norm))
                if len_diff > max(len(normalized_text), len(seen_norm)) * 0.3:
                    continue
                
                # Jaccard similarity (faster than SequenceMatcher for long texts)
                jaccard_sim = self._jaccard_similarity(normalized_text, seen_norm)
                if jaccard_sim > similarity_threshold:
                    is_similar = True
                    break
                
                # Sequence similarity for close matches
                if jaccard_sim > 0.6:
                    seq_sim = SequenceMatcher(None, normalized_text, seen_norm).ratio()
                    if seq_sim > similarity_threshold:
                        is_similar = True
                        break
            
            if not is_similar:
                unique_data.append(item)
                seen_texts.add(original_text.lower().strip())
                seen_normalized.add(normalized_text)
        
        print(f"✅ Kept {len(unique_data)}/{len(data)} unique samples")
        return unique_data
    
    def _normalize_text_for_comparison(self, text: str) -> str:
        """Chuẩn hóa text để so sánh chính xác"""
        # Remove quotes
        text = text.strip('"\'')
        
        # Lowercase
        text = text.lower().strip()
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove punctuation for comparison
        text = re.sub(r'[^\w\s]', '', text)
        
        # Remove common stop words that don't change meaning
        stop_words = ['tôi', 'em', 'anh', 'chị', 'có', 'là', 'thể', 'được', 'không']
        words = text.split()
        words = [w for w in words if w not in stop_words or len(words) <= 3]
        
        return ' '.join(words)
    
    def _jaccard_similarity(self, text1: str, text2: str) -> float:
        """Tính Jaccard similarity (nhanh hơn cho texts dài)"""
        set1 = set(text1.split())
        set2 = set(text2.split())
        
        intersection = len(set1 & set2)
        union = len(set1 | set2)
        
        return intersection / union if union > 0 else 0.0

    def augment_dataset(self, df: pd.DataFrame, target_size_per_intent: int = 200) -> pd.DataFrame:
        """Tăng cường toàn bộ dataset"""
        print(f"\n🎯 Augmenting dataset to {target_size_per_intent} samples per intent")
        
        all_augmented_data = []
        
        # Add original data
        all_augmented_data.extend(df.to_dict('records'))
        
        # Analyze current distribution
        distribution = df['intent'].value_counts().to_dict()
        
        for intent, current_count in distribution.items():
            if current_count < target_size_per_intent:
                needed = target_size_per_intent - current_count
                print(f"🔄 {intent}: có {current_count}, cần thêm {needed}")
                
                intent_data = df[df['intent'] == intent]
                augmented_samples = self.augment_intent_data(intent_data, needed * 2)  # Tạo nhiều hơn để sau này filter
                
                all_augmented_data.extend(augmented_samples)
                print(f"  ✅ Đã tạo {len(augmented_samples)} mẫu cho {intent}")
            else:
                print(f"✅ {intent}: {current_count} (đủ)")
        
        # BƯỚC 1: Remove duplicates siêu chặt chẽ
        print("\n🧹 BƯỚC 1: Removing duplicates and similar samples...")
        unique_data = self.remove_duplicates(all_augmented_data, similarity_threshold=0.85)
        
        # BƯỚC 2: Final validation - check pandas duplicates
        print("\n🔍 BƯỚC 2: Final pandas duplicate check...")
        temp_df = pd.DataFrame(unique_data)
        
        # Check exact text duplicates
        before_count = len(temp_df)
        temp_df = temp_df.drop_duplicates(subset=['text'], keep='first')
        after_count = len(temp_df)
        
        if before_count != after_count:
            print(f"⚠️ Removed {before_count - after_count} additional exact duplicates")
        
        # BƯỚC 3: Cân bằng lại nếu cần
        print("\n⚖️ BƯỚC 3: Final balancing...")
        final_balanced_data = []
        
        for intent in temp_df['intent'].unique():
            intent_samples = temp_df[temp_df['intent'] == intent]
            
            if len(intent_samples) > target_size_per_intent:
                # Random sample to target size
                intent_samples = intent_samples.sample(n=target_size_per_intent, random_state=42)
                print(f"  📉 {intent}: reduced to {target_size_per_intent} samples")
            else:
                print(f"  ✅ {intent}: kept {len(intent_samples)} samples")
            
            final_balanced_data.extend(intent_samples.to_dict('records'))
        
        # Create final DataFrame
        final_df = pd.DataFrame(final_balanced_data)
        
        # Shuffle
        final_df = final_df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        # BƯỚC 4: Kiểm tra cuối cùng
        print("\n🔎 BƯỚC 4: Final quality check...")
        duplicates_check = final_df['text'].duplicated().sum()
        if duplicates_check > 0:
            print(f"❌ WARNING: Still {duplicates_check} duplicates found!")
            final_df = final_df.drop_duplicates(subset=['text'], keep='first')
        else:
            print("✅ No duplicates found - dataset is clean!")
        
        return final_df

    def save_augmented_dataset(self, df: pd.DataFrame, output_path: str):
        """Lưu dataset đã tăng cường với validation chất lượng"""
        
        # QUALITY VALIDATION TRƯỚC KHI LƯU
        print("\n🔍 QUALITY VALIDATION:")
        
        # 1. Check duplicates
        duplicates = df['text'].duplicated().sum()
        print(f"  Duplicates: {duplicates} {'✅' if duplicates == 0 else '❌'}")
        
        # 2. Check empty texts
        empty_texts = df['text'].isna().sum() + (df['text'] == '').sum() + (df['text'] == '""').sum()
        print(f"  Empty texts: {empty_texts} {'✅' if empty_texts == 0 else '❌'}")
        
        # 3. Check text length distribution
        text_lengths = df['text'].str.len()
        print(f"  Text length - Min: {text_lengths.min()}, Max: {text_lengths.max()}, Avg: {text_lengths.mean():.1f}")
        
        # 4. Check for obviously bad samples
        bad_samples = 0
        for text in df['text'].values:
            if len(str(text).strip().strip('"')) < 5:  # Too short
                bad_samples += 1
            elif str(text).count('!@#$%') > 0 and len(str(text)) < 20:  # Random characters
                bad_samples += 1
        print(f"  Potentially bad samples: {bad_samples} {'✅' if bad_samples < len(df) * 0.05 else '❌'}")
        
        # 5. Remove any remaining issues
        if duplicates > 0:
            df = df.drop_duplicates(subset=['text'], keep='first')
            print("  🧹 Removed remaining duplicates")
        
        if empty_texts > 0:
            df = df[df['text'].notna() & (df['text'] != '') & (df['text'] != '""')]
            print("  🧹 Removed empty texts")
        
        # Save clean dataset
        df.to_csv(output_path, index=False, encoding='utf-8-sig')
        print(f"\n💾 Saved CLEAN augmented dataset: {output_path}")
        
        # Final statistics
        print("\n📊 FINAL CLEAN STATISTICS:")
        distribution = df['intent'].value_counts().to_dict()
        total = len(df)
        
        for intent, count in sorted(distribution.items()):
            percentage = (count / total) * 100
            print(f"  {intent}: {count} ({percentage:.1f}%)")
        
        print(f"\n🎉 Total CLEAN samples: {total}")
        
        # Save quality report
        quality_report = {
            'total_samples': int(total),
            'duplicates_removed': int(duplicates),
            'empty_texts_removed': int(empty_texts),
            'bad_samples_detected': int(bad_samples),
            'intent_distribution': {k: int(v) for k, v in distribution.items()},
            'avg_text_length': float(text_lengths.mean()),
            'min_text_length': int(text_lengths.min()),
            'max_text_length': int(text_lengths.max())
        }
        
        report_path = output_path.replace('.csv', '_quality_report.json')
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(quality_report, f, ensure_ascii=False, indent=2)
        
        print(f"📋 Quality report saved: {report_path}")

def main():
    print("🚀 Advanced Medical Data Augmentation")
    print("=" * 60)
    
    augmenter = MedicalDataAugmenter()
    
    # Load current dataset
    input_file = "data/medical_intent_dataset_v4_balanced.csv"
    df = augmenter.load_dataset(input_file)
    
    # Display current distribution
    print("\n📊 Current distribution:")
    current_dist = df['intent'].value_counts().to_dict()
    for intent, count in sorted(current_dist.items()):
        print(f"  {intent}: {count}")
    
    # Augment dataset
    target_per_intent = 300  # Tăng mỗi intent lên 300 samples
    augmented_df = augmenter.augment_dataset(df, target_per_intent)
    
    # Save result
    output_file = "data/medical_intent_dataset_v5_mega_augmented.csv"
    augmenter.save_augmented_dataset(augmented_df, output_file)
    
    print(f"\n✨ Augmentation completed!")
    print(f"📁 Input: {input_file} ({len(df)} samples)")
    print(f"📁 Output: {output_file} ({len(augmented_df)} samples)")
    print(f"📈 Growth: +{len(augmented_df) - len(df)} samples ({((len(augmented_df) - len(df)) / len(df) * 100):.1f}%)")

if __name__ == "__main__":
    main()