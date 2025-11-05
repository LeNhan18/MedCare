"""
Configuration settings for the Medical Chatbot API
"""
import os
from typing import List
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    """Application settings"""
    
    # App Info
    APP_NAME: str = "Medical Chatbot API"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = True
    
    # Database (MySQL) - Update password in .env file
    DATABASE_URL: str = "mysql+aiomysql://root:nhan1811@localhost:3306/medchatbot"
    DATABASE_URL_SYNC: str = "mysql+pymysql://root:nhan1811@localhost:3306/medchatbot"
    
    # Security
    SECRET_KEY: str = "lethanhnhan-2025-medchatbot"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    
    # CORS
    CORS_ORIGINS: List[str] = [
        "http://localhost:3000",
        "http://localhost:8080",
        "http://localhost:5173",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:8080",
        "http://127.0.0.1:5173",
    ]
    
    # AI Models
    MODEL_PATH: str = "../models"
    HUGGINGFACE_CACHE: str = "./cache"
    
    # Vietnamese NLP
    UNDERTHESEA_CACHE: str = "./cache/underthesea"
    
    # Logging
    LOG_LEVEL: str = "INFO"
    
    class Config:
        env_file = ".env"
        case_sensitive = True

# Global settings instance
settings = Settings()