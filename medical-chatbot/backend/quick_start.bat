@echo off
echo 🏥 Medical Chatbot - Quick Start

echo 📦 Installing Python packages...
pip install fastapi uvicorn sqlalchemy aiomysql pymysql mysql-connector-python python-jose passlib python-multipart pydantic-settings loguru python-dotenv

echo ✅ Packages installed!

echo.
echo � IMPORTANT: Update your MySQL password in .env file!
echo Open .env file and replace 'your_password' with your actual MySQL password
echo.

echo �🗄️ Make sure MySQL is running with database 'medchatbot'
echo You can create it with: mysql -u root -p -e "CREATE DATABASE medchatbot;"

echo.
echo Press any key when you have updated .env file...
pause

echo.
echo 🚀 Starting server...
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

pause