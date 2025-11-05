"""
Pydantic schemas for API requests and responses
"""
from pydantic import BaseModel, EmailStr, Field
from typing import Optional, List, Dict, Any
from datetime import datetime
from enum import Enum

# User Schemas
class UserBase(BaseModel):
    username: str = Field(..., min_length=3, max_length=50)
    email: EmailStr
    full_name: str = Field(..., min_length=1, max_length=200)

class UserCreate(UserBase):
    password: str = Field(..., min_length=6, max_length=100)

class UserLogin(BaseModel):
    username: str
    password: str

class UserResponse(UserBase):
    id: int
    is_active: bool
    created_at: datetime
    
    class Config:
        from_attributes = True

class Token(BaseModel):
    access_token: str
    token_type: str
    user: UserResponse

# Chat Schemas
class MessageType(str, Enum):
    TEXT = "text"
    VOICE = "voice"
    IMAGE = "image"

class SenderType(str, Enum):
    USER = "user"
    BOT = "bot"

class MessageCreate(BaseModel):
    content: str = Field(..., min_length=1)
    message_type: MessageType = MessageType.TEXT
    chat_session_id: Optional[int] = None
    message_metadata: Optional[Dict[str, Any]] = None

class MessageResponse(BaseModel):
    id: int
    content: str
    message_type: MessageType
    sender_type: SenderType
    intent: Optional[str] = None
    confidence: Optional[str] = None
    message_metadata: Optional[Dict[str, Any]] = None
    created_at: datetime
    
    class Config:
        from_attributes = True

class ChatSessionCreate(BaseModel):
    title: Optional[str] = "New Chat"

class ChatSessionResponse(BaseModel):
    id: int
    title: str
    created_at: datetime
    updated_at: datetime
    is_active: bool
    message_count: Optional[int] = 0
    
    class Config:
        from_attributes = True

class ChatSessionWithMessages(ChatSessionResponse):
    messages: List[MessageResponse] = []

# Medical Schemas
class IntentType(str, Enum):
    SYMPTOM_CHECK = "symptom_check"
    DRUG_INFO = "drug_info"
    EMERGENCY = "emergency"
    GENERAL_HEALTH = "general_health"
    APPOINTMENT = "appointment"
    UNKNOWN = "unknown"

class MedicalAnalysis(BaseModel):
    intent: IntentType
    confidence: float = Field(..., ge=0.0, le=1.0)
    entities: List[str] = []
    keywords: List[str] = []
    severity: str = "normal"  # low, normal, high, emergency
    
class MedicalResponse(BaseModel):
    message: str
    analysis: MedicalAnalysis
    suggestions: List[str] = []
    quick_replies: List[str] = []
    recommended_drugs: List[str] = []
    
class DrugInfo(BaseModel):
    id: int
    name: str
    generic_name: Optional[str] = None
    description: Optional[str] = None
    usage: Optional[str] = None
    dosage: Optional[str] = None
    side_effects: Optional[str] = None
    contraindications: Optional[str] = None
    price_range: Optional[str] = None
    availability: bool = True
    
    class Config:
        from_attributes = True

class DrugSearch(BaseModel):
    query: str = Field(..., min_length=1, max_length=200)
    limit: Optional[int] = Field(10, ge=1, le=50)

# Voice Schemas
class VoiceRequest(BaseModel):
    audio_data: str  # base64 encoded audio
    language: str = "vi"  # Vietnamese by default
    
class VoiceResponse(BaseModel):
    text: str
    confidence: float
    language: str

# General Response Schemas
class SuccessResponse(BaseModel):
    message: str
    success: bool = True
    data: Optional[Dict[str, Any]] = None

class ErrorResponse(BaseModel):
    message: str
    error_code: Optional[str] = None
    success: bool = False