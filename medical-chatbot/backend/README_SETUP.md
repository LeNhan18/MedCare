# Medical Chatbot Backend - MySQL với Password

## 🚀 Hướng dẫn nhanh

### Bước 1: Cài đặt packages
```bash
cd "e:\MedCare\medical-chatbot\backend"
pip install -r requirements_simple.txt
```

### Bước 2: Setup MySQL Database
```bash
# Tạo database (nhập password khi được hỏi)
mysql -u root -p -e "CREATE DATABASE medchatbot;"
```

### Bước 3: Cập nhật .env file
Mở file `.env` và thay `your_password` bằng password MySQL của bạn:

```
DATABASE_URL=mysql+aiomysql://root:your_actual_password@localhost:3306/medchatbot
DATABASE_URL_SYNC=mysql+pymysql://root:your_actual_password@localhost:3306/medchatbot
```

### Bước 4: Chạy server
```bash
uvicorn app.main:app --reload --port 8000
```

## 🔧 Hoặc dùng script tự động

### Cách 1: Quick start (cần update .env thủ công)
```bash
quick_start.bat
```

### Cách 2: Setup tự động với password
```bash
python setup_db_with_password.py
```

## 📱 Sau khi chạy xong:

- **API Server**: http://localhost:8000
- **API Docs**: http://localhost:8000/docs  
- **Health Check**: http://localhost:8000/health

## 🔑 Database Credentials:

- **Host**: localhost:3306
- **Database**: medchatbot
- **User**: root
- **Password**: [your MySQL password]

Backend sẽ tự động tạo tables và insert dữ liệu mẫu khi chạy lần đầu!