# Medical Chatbot Backend API

FastAPI backend for Medical Chatbot application with AI integration.

## Features

- 🔐 JWT Authentication
- 🤖 AI-powered medical consultation
- 💊 Vietnamese drug database
- 📱 Real-time chat API
- 🎙️ Voice processing
- 📊 Analytics and logging

## Setup

### Prerequisites

- Python 3.9+
- PostgreSQL/MySQL (or SQLite for development)
- Redis (for caching)

### Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Environment setup
cp .env.example .env
# Edit .env with your configuration

# Database migration
alembic upgrade head

# Run development server
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

## API Documentation

Once running, visit:
- API Docs: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

## Project Structure

```
backend/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI app entry point
│   ├── config.py            # Configuration settings
│   ├── database.py          # Database connection
│   ├── models/              # SQLAlchemy models
│   ├── schemas/             # Pydantic schemas
│   ├── api/                 # API routes
│   ├── services/            # Business logic
│   ├── utils/               # Utilities
│   └── ml/                  # AI/ML models
├── migrations/              # Alembic migrations
├── tests/                   # Test files
├── requirements.txt
├── .env.example
└── README.md
```

## Environment Variables

```env
# Database
DATABASE_URL=postgresql://user:password@localhost/medchat_db
REDIS_URL=redis://localhost:6379

# Security
SECRET_KEY=your-secret-key
ACCESS_TOKEN_EXPIRE_MINUTES=30

# AI Models
MODEL_PATH=./models/
HUGGINGFACE_TOKEN=your-token

# External APIs
OPENAI_API_KEY=your-openai-key
GOOGLE_TRANSLATE_KEY=your-google-key
```

## Deployment

### Docker

```bash
# Build image
docker build -t medchat-backend .

# Run container
docker run -p 8000:8000 medchat-backend
```

### Production

- Use Gunicorn with Uvicorn workers
- Set up reverse proxy (Nginx)
- Configure SSL certificates
- Set up monitoring (Prometheus/Grafana)