from fastapi import FastAPI, HTTPException, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer
from contextlib import asynccontextmanager
import uvicorn
from loguru import logger

from app.config import settings
from app.database import init_db
from app.api import auth, chat, medical, users
from app.ml.model_manager import ModelManager

# Initialize security
security = HTTPBearer()

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager"""
    # Startup
    logger.info("Starting Medical Chatbot API...")
    
    # Initialize database
    await init_db()
    
    # Load AI models
    model_manager = ModelManager()
    await model_manager.load_models()
    app.state.model_manager = model_manager
    
    logger.info("API startup complete")
    
    yield
    
    # Shutdown
    logger.info("Shutting down Medical Chatbot API...")

# Create FastAPI app
app = FastAPI(
    title="Medical Chatbot API",
    description="AI-powered Vietnamese Medical Chatbot Backend",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(auth.router, prefix="/api/v1/auth", tags=["Authentication"])
app.include_router(users.router, prefix="/api/v1/users", tags=["Users"])
app.include_router(chat.router, prefix="/api/v1/chat", tags=["Chat"])
app.include_router(medical.router, prefix="/api/v1/medical", tags=["Medical"])

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Medical Chatbot API",
        "version": "1.0.0",
        "status": "active",
        "docs": "/docs"
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": "2024-01-01T00:00:00Z"
    }

@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Global HTTP exception handler"""
    logger.error(f"HTTP {exc.status_code}: {exc.detail}")
    return {
        "error": exc.detail,
        "status_code": exc.status_code
    }

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )