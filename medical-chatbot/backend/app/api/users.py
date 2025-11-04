"""
Users API routes
"""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from typing import List

from app.database import get_async_db, User
from app.schemas import UserResponse
from app.api.auth import get_current_user

router = APIRouter()

@router.get("/profile", response_model=UserResponse)
async def get_user_profile(current_user: User = Depends(get_current_user)):
    """Get current user profile"""
    return UserResponse(
        id=current_user.id,
        username=current_user.username,
        email=current_user.email,
        full_name=current_user.full_name,
        is_active=current_user.is_active,
        created_at=current_user.created_at
    )

@router.put("/profile", response_model=UserResponse)
async def update_user_profile(
    full_name: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_async_db)
):
    """Update user profile"""
    try:
        await db.execute(
            "UPDATE users SET full_name = :full_name, updated_at = NOW() WHERE id = :user_id",
            {"full_name": full_name, "user_id": current_user.id}
        )
        await db.commit()
        
        # Get updated user
        result = await db.execute(
            "SELECT * FROM users WHERE id = :user_id",
            {"user_id": current_user.id}
        )
        updated_user = result.fetchone()
        
        return UserResponse(
            id=updated_user.id,
            username=updated_user.username,
            email=updated_user.email,
            full_name=updated_user.full_name,
            is_active=updated_user.is_active,
            created_at=updated_user.created_at
        )
        
    except Exception as e:
        await db.rollback()
        raise HTTPException(status_code=500, detail=f"Failed to update profile: {str(e)}")

@router.get("/stats")
async def get_user_stats(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_async_db)
):
    """Get user statistics"""
    try:
        # Get chat sessions count
        sessions_result = await db.execute(
            "SELECT COUNT(*) as count FROM chat_sessions WHERE user_id = :user_id AND is_active = true",
            {"user_id": current_user.id}
        )
        sessions_count = sessions_result.fetchone().count
        
        # Get messages count
        messages_result = await db.execute(
            "SELECT COUNT(*) as count FROM messages WHERE user_id = :user_id",
            {"user_id": current_user.id}
        )
        messages_count = messages_result.fetchone().count
        
        # Get latest activity
        activity_result = await db.execute(
            """
            SELECT MAX(created_at) as last_activity 
            FROM messages 
            WHERE user_id = :user_id
            """,
            {"user_id": current_user.id}
        )
        last_activity = activity_result.fetchone().last_activity
        
        return {
            "total_chat_sessions": sessions_count,
            "total_messages": messages_count,
            "last_activity": last_activity,
            "account_created": current_user.created_at,
            "account_status": "active" if current_user.is_active else "inactive"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get user stats: {str(e)}")