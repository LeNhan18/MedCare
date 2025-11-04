# Medical AI System - Đồ Án Chuyên Ngành

## Mô tả dự án
Hệ thống AI y tế với các tính năng:
- Named Entity Recognition (NER) cho tiếng Việt y tế
- Drug Recommendation System
- Medical Chatbot

## Cấu trúc dự án

### Core Models
- `src/training/train_phobert_ner.py` - Training NER model với PhoBERT
- `src/training/train_drug_recommender.py` - Training drug recommender
- `src/models/smart_drug_recommender.py` - Smart recommendation system

### Data Processing
- `src/data_processing/medical_dataset_research.py` - Dataset research tool
- `data/` - Datasets và processed data

### Results & Evaluation  
- `results/` - Kết quả training và evaluation
- `visualizations/` - Biểu đồ và visualization
- `models/` - Trained models

### Documentation
- `docs/` - Documentation và báo cáo
- `notebooks/` - Jupyter notebooks cho analysis

## Cài đặt
```bash
pip install -r requirements.txt
```

## Chạy training
```bash
# NER training
python src/training/train_phobert_ner.py

# Drug recommender training  
python src/training/train_drug_recommender.py

# Smart recommender (no training needed)
python src/models/smart_drug_recommender.py
```

## Tác giả
[Tên sinh viên] - Đồ án chuyên ngành AI/ML
