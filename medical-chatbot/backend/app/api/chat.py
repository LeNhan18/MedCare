"""
Chat API routes
"""
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession
from typing import List

from app.database import get_async_db, User, ChatSession, Message
from app.schemas import (
    MessageCreate, MessageResponse, ChatSessionCreate, 
    ChatSessionResponse, ChatSessionWithMessages, MedicalResponse
)
from app.api.auth import get_current_user
from app.ml.medical_ai import MedicalAI

router = APIRouter()

@router.post("/sessions", response_model=ChatSessionResponse)
async def create_chat_session(
    session_data: ChatSessionCreate,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_async_db)
):
    """Create new chat session"""
    try:
        new_session = ChatSession(
            user_id=current_user.id,
            title=session_data.title
        )
        
        db.add(new_session)
        await db.commit()
        await db.refresh(new_session)
        
        return ChatSessionResponse(
            id=new_session.id,
            title=new_session.title,
            created_at=new_session.created_at,
            updated_at=new_session.updated_at,
            is_active=new_session.is_active,
            message_count=0
        )
        
    except Exception as e:
        await db.rollback()
        raise HTTPException(status_code=500, detail=f"Failed to create chat session: {str(e)}")

@router.get("/sessions", response_model=List[ChatSessionResponse])
async def get_chat_sessions(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_async_db)
):
    """Get user's chat sessions"""
    try:
        result = await db.execute(
            """
            SELECT cs.*, COUNT(m.id) as message_count
            FROM chat_sessions cs
            LEFT JOIN messages m ON cs.id = m.chat_session_id
            WHERE cs.user_id = :user_id AND cs.is_active = true
            GROUP BY cs.id
            ORDER BY cs.updated_at DESC
            """,
            {"user_id": current_user.id}
        )
        
        sessions = []
        for row in result.fetchall():
            sessions.append(ChatSessionResponse(
                id=row.id,
                title=row.title,
                created_at=row.created_at,
                updated_at=row.updated_at,
                is_active=row.is_active,
                message_count=row.message_count or 0
            ))
        
        return sessions
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get chat sessions: {str(e)}")

@router.get("/sessions/{session_id}", response_model=ChatSessionWithMessages)
async def get_chat_session(
    session_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_async_db)
):
    """Get specific chat session with messages"""
    try:
        # Verify session belongs to user
        session_result = await db.execute(
            "SELECT * FROM chat_sessions WHERE id = :session_id AND user_id = :user_id",
            {"session_id": session_id, "user_id": current_user.id}
        )
        session = session_result.fetchone()
        
        if not session:
            raise HTTPException(status_code=404, detail="Chat session not found")
        
        # Get messages
        messages_result = await db.execute(
            """
            SELECT * FROM messages 
            WHERE chat_session_id = :session_id 
            ORDER BY created_at ASC
            """,
            {"session_id": session_id}
        )
        
        messages = []
        for msg in messages_result.fetchall():
            messages.append(MessageResponse(
                id=msg.id,
                content=msg.content,
                message_type=msg.message_type,
                sender_type=msg.sender_type,
                intent=msg.intent,
                confidence=msg.confidence,
                message_metadata=msg.message_metadata,
                created_at=msg.created_at
            ))
        
        return ChatSessionWithMessages(
            id=session.id,
            title=session.title,
            created_at=session.created_at,
            updated_at=session.updated_at,
            is_active=session.is_active,
            message_count=len(messages),
            messages=messages
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get chat session: {str(e)}")

@router.post("/sessions/{session_id}/messages", response_model=MedicalResponse)
async def send_message(
    session_id: int,
    message_data: MessageCreate,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_async_db)
):
    """Send message and get AI response"""
    try:
        # Verify session belongs to user
        session_result = await db.execute(
            "SELECT * FROM chat_sessions WHERE id = :session_id AND user_id = :user_id",
            {"session_id": session_id, "user_id": current_user.id}
        )
        session = session_result.fetchone()
        
        if not session:
            raise HTTPException(status_code=404, detail="Chat session not found")
        
        # Save user message
        user_message = Message(
            chat_session_id=session_id,
            user_id=current_user.id,
            content=message_data.content,
            message_type=message_data.message_type,
            sender_type="user",
            message_metadata=message_data.message_metadata
        )
        
        db.add(user_message)
        await db.flush()  # Get message ID
        
        # Get AI response
        medical_ai = MedicalAI()
        ai_response = await medical_ai.process_message(message_data.content)
        
        # Save bot message
        bot_message = Message(
            chat_session_id=session_id,
            user_id=current_user.id,
            content=ai_response.message,
            message_type="text",
            sender_type="bot",
            intent=ai_response.analysis.intent,
            confidence=str(ai_response.analysis.confidence),
            message_metadata={
                "analysis": ai_response.analysis.dict(),
                "suggestions": ai_response.suggestions,
                "quick_replies": ai_response.quick_replies
            }
        )
        
        db.add(bot_message)
        
        # Update session timestamp
        await db.execute(
            "UPDATE chat_sessions SET updated_at = NOW() WHERE id = :session_id",
            {"session_id": session_id}
        )
        
        await db.commit()
        
        return ai_response
        
    except HTTPException:
        raise
    except Exception as e:
        await db.rollback()
        raise HTTPException(status_code=500, detail=f"Failed to process message: {str(e)}")

@router.delete("/sessions/{session_id}")
async def delete_chat_session(
    session_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_async_db)
):
    """Delete chat session"""
    try:
        # Verify session belongs to user
        result = await db.execute(
            "UPDATE chat_sessions SET is_active = false WHERE id = :session_id AND user_id = :user_id",
            {"session_id": session_id, "user_id": current_user.id}
        )
        
        if result.rowcount == 0:
            raise HTTPException(status_code=404, detail="Chat session not found")
        
        await db.commit()
        return {"message": "Chat session deleted successfully"}
        
    except HTTPException:
        raise
    except Exception as e:
        await db.rollback()
        raise HTTPException(status_code=500, detail=f"Failed to delete chat session: {str(e)}")