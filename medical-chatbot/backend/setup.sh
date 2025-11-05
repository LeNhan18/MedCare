#!/bin/bash

# Medical Chatbot Backend Setup Script

echo "🏥 Setting up Medical Chatbot Backend..."

# Create virtual environment
echo "📦 Creating Python virtual environment..."
python -m venv venv

# Activate virtual environment (Windows)
if [[ "$OSTYPE" == "msys" || "$OSTYPE" == "cygwin" ]]; then
    source venv/Scripts/activate
else
    source venv/bin/activate
fi

echo "✅ Virtual environment activated"

# Install dependencies
echo "📦 Installing Python dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

echo "✅ Dependencies installed"

# Copy environment file
if [ ! -f .env ]; then
    echo "📝 Creating .env file..."
    cp .env.example .env
    echo "✅ .env file created - please update with your settings"
else
    echo "ℹ️ .env file already exists"
fi

# Create cache directories
echo "📁 Creating cache directories..."
mkdir -p cache
mkdir -p cache/underthesea
mkdir -p logs

echo "✅ Cache directories created"

# Database setup instructions
echo ""
echo "🗄️ MySQL Database Setup Required:"
echo "1. Install MySQL Server"
echo "2. Create database: mysql -e \"CREATE DATABASE medchatbot;\""
echo "3. Create user: mysql -e \"CREATE USER 'medchatbot'@'localhost' IDENTIFIED BY 'medchatbot123';\""
echo "4. Grant privileges: mysql -e \"GRANT ALL PRIVILEGES ON medchatbot.* TO 'medchatbot'@'localhost';\""
echo "5. Flush privileges: mysql -e \"FLUSH PRIVILEGES;\""
echo ""

echo "🚀 Backend setup complete!"
echo ""
echo "To start the server:"
echo "1. Activate virtual environment: source venv/bin/activate (Linux/Mac) or venv\\Scripts\\activate (Windows)"
echo "2. Set up database (see instructions above)"
echo "3. Run: uvicorn app.main:app --reload --host 0.0.0.0 --port 8000"
echo ""
echo "API will be available at: http://localhost:8000"
echo "API documentation: http://localhost:8000/docs"