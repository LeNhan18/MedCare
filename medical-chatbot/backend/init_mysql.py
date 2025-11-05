"""
MySQL Database initialization script
"""
import asyncio
import mysql.connector
from mysql.connector import Error
from sqlalchemy import create_engine, text
from app.config import settings
from app.database import Base, engine
import json
import os

def create_mysql_database():
    """Create MySQL database if it doesn't exist"""
    try:
        # Parse database URL to get connection info
        # mysql+pymysql://medchatbot:medchatbot123@localhost:3306/medchatbot
        url_parts = settings.DATABASE_URL_SYNC.split('/')
        db_name = url_parts[-1]
        
        # Connect without specifying database
        connection = mysql.connector.connect(
            host='localhost',
            user='root',  # Use root to create database
            password=''   # Update with your MySQL root password
        )
        
        if connection.is_connected():
            cursor = connection.cursor()
            
            # Create database
            cursor.execute(f"CREATE DATABASE IF NOT EXISTS {db_name}")
            print(f"✅ Database '{db_name}' created successfully")
            
            # Create user and grant privileges
            cursor.execute(f"CREATE USER IF NOT EXISTS 'medchatbot'@'localhost' IDENTIFIED BY 'medchatbot123'")
            cursor.execute(f"GRANT ALL PRIVILEGES ON {db_name}.* TO 'medchatbot'@'localhost'")
            cursor.execute("FLUSH PRIVILEGES")
            print("✅ User 'medchatbot' created and granted privileges")
            
    except Error as e:
        print(f"❌ Error connecting to MySQL: {e}")
        print("Please make sure MySQL is running and update the root password in this script")
    finally:
        if connection.is_connected():
            cursor.close()
            connection.close()

def create_tables():
    """Create all database tables"""
    try:
        Base.metadata.create_all(bind=engine)
        print("✅ Database tables created successfully")
    except Exception as e:
        print(f"❌ Error creating tables: {e}")

def insert_sample_data():
    """Insert sample data into the database"""
    try:
        with engine.connect() as connection:
            # Check if data already exists
            result = connection.execute(text("SELECT COUNT(*) FROM drugs"))
            count = result.scalar()
            
            if count > 0:
                print("ℹ️ Sample data already exists")
                return
            
            # Insert sample drugs
            sample_drugs = [
                {
                    'name': 'Paracetamol',
                    'generic_name': 'Acetaminophen',
                    'description': 'Thuốc giảm đau, hạ sốt',
                    'usage': 'Giảm đau nhẹ đến vừa, hạ sốt',
                    'dosage': '500mg-1g mỗi 4-6 giờ',
                    'side_effects': 'Hiếm khi có tác dụng phụ ở liều thông thường',
                    'contraindications': 'Suy gan nghiêm trọng',
                    'price_range': '2,000 - 5,000 VNĐ'
                },
                {
                    'name': 'Ibuprofen',
                    'generic_name': 'Ibuprofen',
                    'description': 'Thuốc chống viêm, giảm đau',
                    'usage': 'Giảm đau, chống viêm, hạ sốt',
                    'dosage': '200-400mg mỗi 4-6 giờ',
                    'side_effects': 'Có thể gây đau dạ dày, buồn nôn',
                    'contraindications': 'Loét dạ dày, suy thận',
                    'price_range': '3,000 - 8,000 VNĐ'
                },
                {
                    'name': 'Amoxicillin',
                    'generic_name': 'Amoxicillin',
                    'description': 'Kháng sinh nhóm penicillin',
                    'usage': 'Điều trị nhiễm trùng do vi khuẩn',
                    'dosage': '250-500mg mỗi 8 giờ',
                    'side_effects': 'Tiêu chảy, buồn nôn, phát ban',
                    'contraindications': 'Dị ứng penicillin',
                    'price_range': '5,000 - 15,000 VNĐ'
                },
                {
                    'name': 'Vitamin C',
                    'generic_name': 'Ascorbic Acid',
                    'description': 'Vitamin tăng cường miễn dịch',
                    'usage': 'Bổ sung vitamin C, tăng sức đề kháng',
                    'dosage': '500mg-1g mỗi ngày',
                    'side_effects': 'Đau bụng nếu dùng liều cao',
                    'contraindications': 'Sỏi thận',
                    'price_range': '1,000 - 3,000 VNĐ'
                },
                {
                    'name': 'Omeprazole',
                    'generic_name': 'Omeprazole',
                    'description': 'Thuốc ức chế acid dạ dày',
                    'usage': 'Điều trị loét dạ dày, trào ngược',
                    'dosage': '20mg mỗi ngày',
                    'side_effects': 'Đau đầu, tiêu chảy',
                    'contraindications': 'Dị ứng thuốc',
                    'price_range': '8,000 - 20,000 VNĐ'
                }
            ]
            
            for drug in sample_drugs:
                connection.execute(text("""
                    INSERT INTO drugs (name, generic_name, description, `usage`, dosage, 
                                     side_effects, contraindications, price_range, availability, 
                                     created_at, updated_at)
                    VALUES (:name, :generic_name, :description, :usage, :dosage, 
                           :side_effects, :contraindications, :price_range, 1, NOW(), NOW())
                """), drug)
            
            # Insert medical knowledge
            medical_knowledge = [
                {
                    'category': 'symptoms',
                    'title': 'Sốt',
                    'content': 'Sốt là phản ứng tự nhiên của cơ thể khi chống lại nhiễm trùng. Cần uống nhiều nước và nghỉ ngơi.',
                    'keywords': '["sốt", "nhiệt độ", "nhiễm trùng"]',
                    'severity_level': 'normal'
                },
                {
                    'category': 'symptoms', 
                    'title': 'Đau đầu',
                    'content': 'Đau đầu có thể do stress, mệt mỏi hoặc các bệnh lý khác. Cần nghỉ ngơi và uống đủ nước.',
                    'keywords': '["đau đầu", "stress", "mệt mỏi"]',
                    'severity_level': 'normal'
                },
                {
                    'category': 'emergency',
                    'title': 'Đau ngực',
                    'content': 'Đau ngực có thể là dấu hiệu của bệnh tim nghiêm trọng. Cần đến bệnh viện ngay lập tức.',
                    'keywords': '["đau ngực", "tim", "cấp cứu"]',
                    'severity_level': 'emergency'
                }
            ]
            
            for knowledge in medical_knowledge:
                connection.execute(text("""
                    INSERT INTO medical_knowledge (category, title, content, keywords, 
                                                 severity_level, created_at, updated_at)
                    VALUES (:category, :title, :content, :keywords, :severity_level, NOW(), NOW())
                """), knowledge)
            
            connection.commit()
            print("✅ Sample data inserted successfully")
            
    except Exception as e:
        print(f"❌ Error inserting sample data: {e}")

def main():
    """Main initialization function"""
    print("🏥 Initializing MySQL database for Medical Chatbot...")
    
    # Step 1: Create database and user
    create_mysql_database()
    
    # Step 2: Create tables
    create_tables()
    
    # Step 3: Insert sample data
    insert_sample_data()
    
    print("🎉 Database initialization completed!")
    print("\nNext steps:")
    print("1. Update .env file with your database credentials")
    print("2. Run: uvicorn app.main:app --reload")
    print("3. Visit http://localhost:8000/docs to see the API")

if __name__ == "__main__":
    main()