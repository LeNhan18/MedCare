"""
Database configuration and models
"""
from sqlalchemy import create_engine, Column, Integer, String, Text, DateTime, Boolean, ForeignKey, JSON
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from datetime import datetime
import asyncpg
import asyncio

from app.config import settings

# Create engines
engine = create_engine(settings.DATABASE_URL_SYNC)
async_engine = create_async_engine(settings.DATABASE_URL.replace("postgresql://", "postgresql+asyncpg://"))

# Session makers
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
AsyncSessionLocal = sessionmaker(async_engine, class_=AsyncSession, expire_on_commit=False)

# Base class
Base = declarative_base()

# Database Models
class User(Base):
    """User model"""
    __tablename__ = "users"
    
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(50), unique=True, index=True, nullable=False)
    email = Column(String(100), unique=True, index=True, nullable=False)
    full_name = Column(String(200), nullable=False)
    hashed_password = Column(String(255), nullable=False)
    is_active = Column(Boolean, default=True)
    is_verified = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    chat_sessions = relationship("ChatSession", back_populates="user")
    messages = relationship("Message", back_populates="user")

class ChatSession(Base):
    """Chat session model"""
    __tablename__ = "chat_sessions"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    title = Column(String(200), default="New Chat")
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    is_active = Column(Boolean, default=True)
    
    # Relationships
    user = relationship("User", back_populates="chat_sessions")
    messages = relationship("Message", back_populates="chat_session")

class Message(Base):
    """Message model"""
    __tablename__ = "messages"
    
    id = Column(Integer, primary_key=True, index=True)
    chat_session_id = Column(Integer, ForeignKey("chat_sessions.id"), nullable=False)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    content = Column(Text, nullable=False)
    message_type = Column(String(20), default="text")  # text, voice, image
    sender_type = Column(String(20), default="user")   # user, bot
    intent = Column(String(50), nullable=True)
    confidence = Column(String(10), nullable=True)
    metadata = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    user = relationship("User", back_populates="messages")
    chat_session = relationship("ChatSession", back_populates="messages")

class Drug(Base):
    """Drug information model"""
    __tablename__ = "drugs"
    
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(200), nullable=False, index=True)
    generic_name = Column(String(200), nullable=True)
    description = Column(Text, nullable=True)
    usage = Column(Text, nullable=True)
    dosage = Column(String(200), nullable=True)
    side_effects = Column(Text, nullable=True)
    contraindications = Column(Text, nullable=True)
    price_range = Column(String(100), nullable=True)
    availability = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

class MedicalKnowledge(Base):
    """Medical knowledge base"""
    __tablename__ = "medical_knowledge"
    
    id = Column(Integer, primary_key=True, index=True)
    category = Column(String(100), nullable=False)  # symptoms, diseases, treatments
    title = Column(String(300), nullable=False)
    content = Column(Text, nullable=False)
    keywords = Column(JSON, nullable=True)
    severity_level = Column(String(20), default="normal")  # low, normal, high, emergency
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

# Database dependency
async def get_async_db():
    """Get async database session"""
    async with AsyncSessionLocal() as session:
        yield session

def get_db():
    """Get sync database session"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

async def init_db():
    """Initialize database"""
    try:
        # Create tables
        async with async_engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        
        print("✅ Database initialized successfully")
        
        # Insert sample data if needed
        await insert_sample_data()
        
    except Exception as e:
        print(f"❌ Database initialization failed: {e}")

async def insert_sample_data():
    """Insert sample medical data"""
    try:
        async with AsyncSessionLocal() as session:
            # Check if data exists
            existing_drugs = await session.execute("SELECT COUNT(*) FROM drugs")
            if existing_drugs.scalar() > 0:
                return
            
            # Sample drugs data
            sample_drugs = [
                {
                    "name": "Paracetamol",
                    "generic_name": "Acetaminophen",
                    "description": "Thuốc giảm đau, hạ sốt",
                    "usage": "Giảm đau nhẹ đến vừa, hạ sốt",
                    "dosage": "500mg-1g mỗi 4-6 giờ",
                    "side_effects": "Hiếm khi có tác dụng phụ ở liều thông thường",
                    "price_range": "2,000 - 5,000 VNĐ"
                },
                {
                    "name": "Ibuprofen",
                    "generic_name": "Ibuprofen",
                    "description": "Thuốc chống viêm, giảm đau",
                    "usage": "Giảm đau, chống viêm, hạ sốt",
                    "dosage": "200-400mg mỗi 4-6 giờ",
                    "side_effects": "Có thể gây đau dạ dày",
                    "price_range": "3,000 - 8,000 VNĐ"
                }
            ]
            
            for drug_data in sample_drugs:
                drug = Drug(**drug_data)
                session.add(drug)
            
            await session.commit()
            print("✅ Sample data inserted successfully")
            
    except Exception as e:
        print(f"❌ Failed to insert sample data: {e}")