#!/usr/bin/env python3
"""
Medical Dataset Research Tool
Tìm kiếm và đánh giá các dataset y tế chất lượng cao cho đồ án chuyên ngành
"""

import requests
import pandas as pd
import json
import os
from urllib.parse import quote
import time

class MedicalDatasetResearcher:
    def __init__(self):
        self.datasets = []
        self.research_results = {}
        
    def research_kaggle_datasets(self):
        """Research medical datasets từ Kaggle"""
        print("=" * 60)
        print("KAGGLE MEDICAL DATASETS RESEARCH")
        print("=" * 60)
        
        # Top medical datasets trên Kaggle (manual curated list)
        kaggle_datasets = [
            {
                'name': 'Medical Cost Personal Dataset',
                'url': 'https://www.kaggle.com/datasets/mirichoi0218/insurance',
                'description': 'Medical insurance costs with demographics',
                'size': '1,338 samples',
                'features': ['age', 'sex', 'bmi', 'children', 'smoker', 'region', 'charges'],
                'use_case': 'Cost prediction, risk assessment',
                'pros': 'Clean, well-documented',
                'cons': 'Small size, US-focused'
            },
            {
                'name': 'Drug Review Dataset (Drugs.com)',
                'url': 'https://www.kaggle.com/datasets/jessicali9530/kuc-hackathon-winter-2018',
                'description': 'Drug reviews with ratings and conditions',
                'size': '215,063 reviews',
                'features': ['drugName', 'condition', 'review', 'rating', 'date', 'usefulCount'],
                'use_case': 'Drug recommendation, sentiment analysis',
                'pros': 'Large size, real user reviews, multiple conditions',
                'cons': 'English only, may need cleaning'
            },
            {
                'name': 'Medical Appointment No Shows',
                'url': 'https://www.kaggle.com/datasets/joniarroba/noshowappointments',
                'description': 'Medical appointment attendance prediction',
                'size': '110,527 appointments',
                'features': ['PatientId', 'AppointmentID', 'Gender', 'Age', 'Neighbourhood', 'Scholarship', 'Hipertension', 'Diabetes', 'Alcoholism', 'Handcap', 'SMS_received', 'No-show'],
                'use_case': 'Predictive analytics, healthcare management',
                'pros': 'Real healthcare data, multiple features',
                'cons': 'Brazil-specific, different domain'
            },
            {
                'name': 'Heart Disease Dataset',
                'url': 'https://www.kaggle.com/datasets/ronitf/heart-disease-uci',
                'description': 'Heart disease prediction dataset',
                'size': '303 samples',
                'features': ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target'],
                'use_case': 'Disease prediction, medical diagnosis',
                'pros': 'Medical gold standard, well-studied',
                'cons': 'Small size, single condition'
            },
            {
                'name': 'Pharmaceutical Drug Spending OECD',
                'url': 'https://www.kaggle.com/datasets/theriley106/pharmaceutical-drug-spending-oecd',
                'description': 'Drug spending by countries and years',
                'size': '2,000+ records',
                'features': ['LOCATION', 'TIME', 'PC_HEALTHXP', 'PC_GDP', 'USD_CAP', 'TOTAL_SPEND'],
                'use_case': 'Healthcare economics, policy analysis',
                'pros': 'International data, economic insights',
                'cons': 'Macro-level, not individual prescriptions'
            },
            {
                'name': 'Medical Text Dataset (Medical Transcriptions)',
                'url': 'https://www.kaggle.com/datasets/tboyle10/medicaltranscriptions',
                'description': 'Medical transcription texts with specialties',
                'size': '4,999 transcriptions',
                'features': ['description', 'medical_specialty', 'sample_name', 'transcription', 'keywords'],
                'use_case': 'NLP, medical text classification, symptom extraction',
                'pros': 'Real medical texts, multiple specialties',
                'cons': 'Unstructured text, needs heavy preprocessing'
            },
            {
                'name': 'FDA Drug Labels Dataset',
                'url': 'https://www.kaggle.com/datasets/fda/drug-labeling',
                'description': 'FDA approved drug labels and information',
                'size': '100,000+ labels',
                'features': ['product_number', 'form', 'strength', 'marketing_status', 'te_code', 'rld', 'rs', 'applicant'],
                'use_case': 'Drug information system, regulatory analysis',
                'pros': 'Authoritative source, comprehensive',
                'cons': 'Complex structure, regulatory focus'
            },
            {
                'name': 'Pharmaceutical Sales Data',
                'url': 'https://www.kaggle.com/datasets/milanzdravkovic/pharma-sales-data',
                'description': 'Pharmaceutical sales with drug categories',
                'size': '600+ records',
                'features': ['Datum', 'M01AB', 'M01AE', 'N02BA', 'N02BE', 'N05B', 'N05C', 'R03', 'R06'],
                'use_case': 'Sales prediction, market analysis',
                'pros': 'Time series data, drug categories',
                'cons': 'Small size, sales-focused'
            }
        ]
        
        print("TOP KAGGLE MEDICAL DATASETS:")
        print("-" * 60)
        
        for i, dataset in enumerate(kaggle_datasets, 1):
            print(f"{i}. {dataset['name']}")
            print(f"   URL: {dataset['url']}")
            print(f"   Description: {dataset['description']}")
            print(f"   Size: {dataset['size']}")
            print(f"   Features: {', '.join(dataset['features'][:5])}{'...' if len(dataset['features']) > 5 else ''}")
            print(f"   Use Case: {dataset['use_case']}")
            print(f"   Pros: {dataset['pros']}")
            print(f"   Cons: {dataset['cons']}")
            print()
        
        return kaggle_datasets
    
    def research_public_medical_apis(self):
        """Research public medical APIs và datasets"""
        print("=" * 60)
        print("PUBLIC MEDICAL APIS & DATASETS")
        print("=" * 60)
        
        public_sources = [
            {
                'name': 'OpenFDA Drug API',
                'url': 'https://open.fda.gov/apis/drug/',
                'description': 'FDA drug adverse events, labeling, and enforcement',
                'access': 'Free API with rate limits',
                'data_size': 'Millions of records',
                'use_case': 'Drug safety, adverse events, drug information',
                'pros': 'Authoritative, comprehensive, real-time',
                'cons': 'API rate limits, complex structure'
            },
            {
                'name': 'RxNorm API (NIH)',
                'url': 'https://rxnav.nlm.nih.gov/APIs.html',
                'description': 'Normalized names for clinical drugs',
                'access': 'Free API',
                'data_size': '100,000+ drug concepts',
                'use_case': 'Drug name normalization, drug relationships',
                'pros': 'Standardized, medical grade',
                'cons': 'US-focused, complex relationships'
            },
            {
                'name': 'DrugBank Open Data',
                'url': 'https://go.drugbank.com/releases/latest',
                'description': 'Comprehensive drug and drug target database',
                'access': 'Free version available',
                'data_size': '14,000+ drugs, 5,000+ targets',
                'use_case': 'Drug discovery, drug interactions, targets',
                'pros': 'Comprehensive, research quality',
                'cons': 'Limited free version, complex format'
            },
            {
                'name': 'PubChem API',
                'url': 'https://pubchem.ncbi.nlm.nih.gov/docs/pug-rest',
                'description': 'Chemical compounds and biological activities',
                'access': 'Free API',
                'data_size': '100+ million compounds',
                'use_case': 'Chemical information, drug properties',
                'pros': 'Massive database, authoritative',
                'cons': 'Chemical focus, not clinical'
            },
            {
                'name': 'SIDER Side Effect Database',
                'url': 'http://sideeffects.embl.de/download/',
                'description': 'Drug side effects from package inserts',
                'access': 'Free download',
                'data_size': '1,400+ drugs, 5,800+ side effects',
                'use_case': 'Side effect prediction, drug safety',
                'pros': 'Curated, research quality',
                'cons': 'Static data, limited updates'
            },
            {
                'name': 'WHO ATC Database',
                'url': 'https://www.whocc.no/atc_ddd_index/',
                'description': 'Anatomical Therapeutic Chemical classification',
                'access': 'Free web access',
                'data_size': '6,000+ substances',
                'use_case': 'Drug classification, therapeutic groups',
                'pros': 'International standard, comprehensive',
                'cons': 'Classification only, no clinical data'
            }
        ]
        
        print("PUBLIC MEDICAL DATA SOURCES:")
        print("-" * 60)
        
        for i, source in enumerate(public_sources, 1):
            print(f"{i}. {source['name']}")
            print(f"   URL: {source['url']}")
            print(f"   Description: {source['description']}")
            print(f"   Access: {source['access']}")
            print(f"   Data Size: {source['data_size']}")
            print(f"   Use Case: {source['use_case']}")
            print(f"   Pros: {source['pros']}")
            print(f"   Cons: {source['cons']}")
            print()
        
        return public_sources
    
    def research_vietnamese_medical_sources(self):
        """Research Vietnamese medical data sources"""
        print("=" * 60)
        print("VIETNAMESE MEDICAL DATA SOURCES")
        print("=" * 60)
        
        vietnamese_sources = [
            {
                'name': 'Vietnamese Drug Database (Thuocbietduoc.com.vn)',
                'url': 'https://thuocbietduoc.com.vn/',
                'description': 'Vietnamese drug information and interactions',
                'access': 'Web scraping possible',
                'estimated_size': '10,000+ drugs',
                'language': 'Vietnamese',
                'use_case': 'Vietnamese drug recommendation, local medicine',
                'pros': 'Vietnamese language, local drugs, comprehensive',
                'cons': 'Requires scraping, legal considerations'
            },
            {
                'name': 'Drugstore.vn Database',
                'url': 'https://www.drugstore.vn/',
                'description': 'Online pharmacy with drug information',
                'access': 'Web scraping',
                'estimated_size': '5,000+ products',
                'language': 'Vietnamese', 
                'use_case': 'Drug availability, pricing, descriptions',
                'pros': 'Current data, real pharmacy',
                'cons': 'Commercial focus, scraping needed'
            },
            {
                'name': 'Ministry of Health Vietnam Drug Database',
                'url': 'https://ddc.gov.vn/',
                'description': 'Official registered drugs in Vietnam',
                'access': 'Public records, may need requests',
                'estimated_size': '20,000+ registrations',
                'language': 'Vietnamese',
                'use_case': 'Official drug registry, regulatory compliance',
                'pros': 'Authoritative, complete registry',
                'cons': 'May require official requests'
            },
            {
                'name': 'Vietnamese Medical Forums',
                'url': 'Various (bacsikhoa.com, vinmec.com, etc.)',
                'description': 'Medical Q&A and discussions',
                'access': 'Web scraping with ethics considerations',
                'estimated_size': '100,000+ posts',
                'language': 'Vietnamese',
                'use_case': 'Symptom descriptions, patient experiences',
                'pros': 'Real patient language, common symptoms',
                'cons': 'Unverified information, privacy concerns'
            }
        ]
        
        print("VIETNAMESE MEDICAL DATA SOURCES:")
        print("-" * 60)
        
        for i, source in enumerate(vietnamese_sources, 1):
            print(f"{i}. {source['name']}")
            print(f"   URL: {source['url']}")
            print(f"   Description: {source['description']}")
            print(f"   Access: {source['access']}")
            print(f"   Estimated Size: {source['estimated_size']}")
            print(f"   Language: {source['language']}")
            print(f"   Use Case: {source['use_case']}")
            print(f"   Pros: {source['pros']}")
            print(f"   Cons: {source['cons']}")
            print()
        
        return vietnamese_sources
    
    def evaluate_datasets_for_thesis(self):
        """Đánh giá datasets phù hợp cho đồ án chuyên ngành"""
        print("=" * 60)
        print("DATASET EVALUATION FOR THESIS PROJECT")
        print("=" * 60)
        
        recommendations = [
            {
                'rank': 1,
                'dataset': 'Drug Review Dataset (Drugs.com) - 215K reviews',
                'why_best': [
                    'Large dataset (215K samples) - sufficient for deep learning',
                    'Real user reviews with sentiment - rich NLP tasks', 
                    'Multiple medical conditions covered',
                    'Drug effectiveness ratings - supervised learning target',
                    'Can be enhanced with Vietnamese translation',
                    'Multiple ML tasks possible (recommendation, sentiment, classification)'
                ],
                'thesis_potential': 'HIGH - Can build multiple models, show progression',
                'research_contribution': 'Multilingual medical NLP, Vietnamese drug recommendation',
                'implementation_complexity': 'Medium-High',
                'novelty': 'High - Vietnamese medical NLP is underexplored'
            },
            {
                'rank': 2,
                'dataset': 'OpenFDA Drug API + Medical Transcriptions',
                'why_best': [
                    'Authoritative medical data from FDA',
                    'Can combine structured + unstructured data',
                    'Real-time API access - modern approach',
                    'Medical transcriptions provide rich text data',
                    'Can show API integration skills'
                ],
                'thesis_potential': 'HIGH - Shows technical depth + real-world application',
                'research_contribution': 'Multi-modal medical AI system',
                'implementation_complexity': 'High',
                'novelty': 'Medium-High - API integration + ML is modern approach'
            },
            {
                'rank': 3,
                'dataset': 'Vietnamese Medical Data (Scraped) + International Dataset',
                'why_best': [
                    'Addresses local Vietnamese medical needs',
                    'Shows data engineering + ML skills', 
                    'Cross-lingual medical AI',
                    'Practical impact for Vietnamese healthcare',
                    'Can compare English vs Vietnamese model performance'
                ],
                'thesis_potential': 'VERY HIGH - Unique Vietnamese focus',
                'research_contribution': 'Vietnamese medical AI, cross-lingual comparison',
                'implementation_complexity': 'Very High',
                'novelty': 'Very High - Few Vietnamese medical AI systems'
            }
        ]
        
        print("RECOMMENDED DATASETS FOR THESIS (RANKED):")
        print("-" * 60)
        
        for rec in recommendations:
            print(f"RANK {rec['rank']}: {rec['dataset']}")
            print(f"  Why Best for Thesis:")
            for reason in rec['why_best']:
                print(f"    - {reason}")
            print(f"  Thesis Potential: {rec['thesis_potential']}")
            print(f"  Research Contribution: {rec['research_contribution']}")
            print(f"  Implementation Complexity: {rec['implementation_complexity']}")
            print(f"  Novelty Factor: {rec['novelty']}")
            print()
        
        return recommendations
    
    def create_action_plan(self):
        """Tạo kế hoạch hành động cụ thể"""
        print("=" * 60)
        print("ACTION PLAN FOR THESIS DATASET")
        print("=" * 60)
        
        action_plans = {
            'Option 1 - Drug Reviews Dataset (RECOMMENDED)': {
                'steps': [
                    '1. Download Drug Review Dataset from Kaggle (215K reviews)',
                    '2. Exploratory Data Analysis (EDA) - visualize distributions', 
                    '3. Data preprocessing - clean text, handle missing values',
                    '4. Translate subset to Vietnamese using Google Translate API',
                    '5. Create multiple ML tasks:',
                    '   a) Drug recommendation based on condition + sentiment',
                    '   b) Rating prediction (regression)',
                    '   c) Condition classification from review text',
                    '   d) Side effect extraction (NER)',
                    '6. Implement multiple models:',
                    '   a) Traditional ML (TF-IDF + SVM/Random Forest)',
                    '   b) Deep Learning (LSTM, BERT)',
                    '   c) Ensemble methods',
                    '7. Evaluate with proper metrics (RMSE, F1, precision, recall)',
                    '8. Compare English vs Vietnamese performance',
                    '9. Deploy as web API for demonstration'
                ],
                'timeline': '8-12 weeks',
                'difficulty': 'Medium-High',
                'thesis_chapters': [
                    'Chapter 1: Literature Review (Medical NLP, Drug Recommendation)',
                    'Chapter 2: Dataset Analysis & Preprocessing', 
                    'Chapter 3: Traditional ML Approaches',
                    'Chapter 4: Deep Learning Models',
                    'Chapter 5: Multilingual Comparison',
                    'Chapter 6: System Implementation & Evaluation',
                    'Chapter 7: Results & Discussion'
                ]
            },
            'Option 2 - Vietnamese Medical Data Collection': {
                'steps': [
                    '1. Design ethical web scraping strategy',
                    '2. Scrape Vietnamese medical websites (thuocbietduoc.com.vn, etc)',
                    '3. Clean and structure Vietnamese medical data',
                    '4. Combine with international datasets for comparison',
                    '5. Build bilingual medical chatbot',
                    '6. Implement cross-lingual transfer learning',
                    '7. Evaluate on Vietnamese medical tasks',
                    '8. Deploy Vietnamese medical assistant'
                ],
                'timeline': '12-16 weeks',
                'difficulty': 'Very High',
                'thesis_chapters': [
                    'Chapter 1: Vietnamese Healthcare Digitization',
                    'Chapter 2: Data Collection & Engineering',
                    'Chapter 3: Cross-lingual Medical NLP',
                    'Chapter 4: Vietnamese Medical Chatbot Architecture',
                    'Chapter 5: Evaluation on Vietnamese Medical Tasks',
                    'Chapter 6: Deployment & User Study'
                ]
            }
        }
        
        for option, plan in action_plans.items():
            print(f"{option}:")
            print(f"Timeline: {plan['timeline']}")
            print(f"Difficulty: {plan['difficulty']}")
            print("\nImplementation Steps:")
            for step in plan['steps']:
                print(f"  {step}")
            print(f"\nSuggested Thesis Structure:")
            for chapter in plan['thesis_chapters']:
                print(f"  {chapter}")
            print("\n" + "="*60 + "\n")
        
        return action_plans
    
    def save_research_report(self):
        """Lưu báo cáo research"""
        report = {
            'research_date': '2025-11-03',
            'kaggle_datasets': self.research_kaggle_datasets(),
            'public_apis': self.research_public_medical_apis(),
            'vietnamese_sources': self.research_vietnamese_medical_sources(),
            'recommendations': self.evaluate_datasets_for_thesis(),
            'action_plans': self.create_action_plan()
        }
        
        os.makedirs('research', exist_ok=True)
        with open('research/medical_dataset_research.json', 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        
        print("Research report saved to: research/medical_dataset_research.json")
        return report

def main():
    """Main research function"""
    print("MEDICAL DATASET RESEARCH FOR THESIS PROJECT")
    print("Comprehensive analysis of available medical datasets")
    print("Focus: Drug recommendation, medical NLP, healthcare AI")
    print("=" * 80)
    
    researcher = MedicalDatasetResearcher()
    
    # Conduct comprehensive research
    researcher.research_kaggle_datasets()
    researcher.research_public_medical_apis() 
    researcher.research_vietnamese_medical_sources()
    researcher.evaluate_datasets_for_thesis()
    researcher.create_action_plan()
    
    # Save research report
    researcher.save_research_report()
    
    print("\nRESEARCH COMPLETE!")
    print("=" * 60)
    print("NEXT STEPS:")
    print("1. Review the recommendations above")
    print("2. Choose your preferred approach (Option 1 or 2)")
    print("3. I'll help implement the selected dataset strategy")
    print("4. We'll build a comprehensive thesis-quality system")
    print("\nWhich option would you like to pursue?")

if __name__ == "__main__":
    main()