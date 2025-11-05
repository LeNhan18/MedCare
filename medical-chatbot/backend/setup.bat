@echo off
REM Medical Chatbot Backend Setup Script for Windows

echo 🏥 Setting up Medical Chatbot Backend...

REM Create virtual environment
echo 📦 Creating Python virtual environment...
python -m venv venv

REM Activate virtual environment
echo ✅ Activating virtual environment...
call venv\Scripts\activate.bat

echo ✅ Virtual environment activated

REM Install dependencies
echo 📦 Installing Python dependencies...
pip install --upgrade pip
pip install -r requirements.txt

echo ✅ Dependencies installed

REM Copy environment file
if not exist .env (
    echo 📝 Creating .env file...
    copy .env.example .env
    echo ✅ .env file created - please update with your settings
) else (
    echo ℹ️ .env file already exists
)

REM Create cache directories
echo 📁 Creating cache directories...
mkdir cache 2>nul
mkdir cache\underthesea 2>nul
mkdir logs 2>nul

echo ✅ Cache directories created

REM Database setup instructions
echo.
echo 🗄️ MySQL Database Setup Required:
echo 1. Install MySQL Server
echo 2. Create database: mysql -e "CREATE DATABASE medchatbot;"
echo 3. Create user: mysql -e "CREATE USER 'medchatbot'@'localhost' IDENTIFIED BY 'medchatbot123';"
echo 4. Grant privileges: mysql -e "GRANT ALL PRIVILEGES ON medchatbot.* TO 'medchatbot'@'localhost';"
echo 5. Flush privileges: mysql -e "FLUSH PRIVILEGES;"
echo.

echo 🚀 Backend setup complete!
echo.
echo To start the server:
echo 1. Activate virtual environment: venv\Scripts\activate.bat
echo 2. Set up database (see instructions above)
echo 3. Run: uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
echo.
echo API will be available at: http://localhost:8000
echo API documentation: http://localhost:8000/docs

pause