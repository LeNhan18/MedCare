"""
Medical information API routes
"""
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession
from typing import List, Optional

from app.database import get_async_db, Drug, MedicalKnowledge
from app.schemas import DrugInfo, DrugSearch, MedicalResponse
from app.api.auth import get_current_user
from app.ml.medical_ai import MedicalAI

router = APIRouter()

@router.get("/drugs/search", response_model=List[DrugInfo])
async def search_drugs(
    q: str = Query(..., min_length=1, max_length=200, description="Search query"),
    limit: int = Query(10, ge=1, le=50, description="Number of results"),
    db: AsyncSession = Depends(get_async_db)
):
    """Search for drugs by name or description"""
    try:
        result = await db.execute(
            """
            SELECT * FROM drugs 
            WHERE (LOWER(name) LIKE LOWER(:query) 
                   OR LOWER(generic_name) LIKE LOWER(:query) 
                   OR LOWER(description) LIKE LOWER(:query))
            AND availability = true
            ORDER BY 
                CASE 
                    WHEN LOWER(name) LIKE LOWER(:exact_query) THEN 1
                    WHEN LOWER(name) LIKE LOWER(:query) THEN 2
                    ELSE 3
                END,
                name
            LIMIT :limit
            """,
            {
                "query": f"%{q}%",
                "exact_query": q,
                "limit": limit
            }
        )
        
        drugs = []
        for row in result.fetchall():
            drugs.append(DrugInfo(
                id=row.id,
                name=row.name,
                generic_name=row.generic_name,
                description=row.description,
                usage=row.usage,
                dosage=row.dosage,
                side_effects=row.side_effects,
                contraindications=row.contraindications,
                price_range=row.price_range,
                availability=row.availability
            ))
        
        return drugs
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to search drugs: {str(e)}")

@router.get("/drugs/{drug_id}", response_model=DrugInfo)
async def get_drug_info(
    drug_id: int,
    db: AsyncSession = Depends(get_async_db)
):
    """Get detailed information about a specific drug"""
    try:
        result = await db.execute(
            "SELECT * FROM drugs WHERE id = :drug_id AND availability = true",
            {"drug_id": drug_id}
        )
        drug = result.fetchone()
        
        if not drug:
            raise HTTPException(status_code=404, detail="Drug not found")
        
        return DrugInfo(
            id=drug.id,
            name=drug.name,
            generic_name=drug.generic_name,
            description=drug.description,
            usage=drug.usage,
            dosage=drug.dosage,
            side_effects=drug.side_effects,
            contraindications=drug.contraindications,
            price_range=drug.price_range,
            availability=drug.availability
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get drug info: {str(e)}")

@router.post("/analyze", response_model=MedicalResponse)
async def analyze_symptoms(
    message: str = Query(..., min_length=1, description="Symptom description"),
    current_user = Depends(get_current_user)
):
    """Analyze symptoms and provide medical recommendations"""
    try:
        medical_ai = MedicalAI()
        response = await medical_ai.analyze_symptoms(message)
        return response
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to analyze symptoms: {str(e)}")

@router.get("/emergency-check")
async def emergency_check(
    symptoms: str = Query(..., min_length=1, description="Emergency symptoms to check")
):
    """Check if symptoms indicate emergency situation"""
    try:
        medical_ai = MedicalAI()
        is_emergency = await medical_ai.check_emergency(symptoms)
        
        return {
            "is_emergency": is_emergency,
            "message": (
                "⚠️ Đây có thể là tình trạng cấp cứu. Hãy đến bệnh viện ngay lập tức!" 
                if is_emergency else 
                "Triệu chứng không có dấu hiệu nguy hiểm nghiêm trọng."
            ),
            "action_required": (
                "IMMEDIATE_MEDICAL_ATTENTION" if is_emergency else "NORMAL_CONSULTATION"
            )
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to check emergency: {str(e)}")

@router.get("/drug-interactions")
async def check_drug_interactions(
    drugs: str = Query(..., description="Comma-separated list of drug names"),
    db: AsyncSession = Depends(get_async_db)
):
    """Check for potential drug interactions"""
    try:
        drug_list = [drug.strip() for drug in drugs.split(",")]
        
        # Get drug information
        drug_info = []
        for drug_name in drug_list:
            result = await db.execute(
                "SELECT * FROM drugs WHERE LOWER(name) = LOWER(:name) OR LOWER(generic_name) = LOWER(:name)",
                {"name": drug_name}
            )
            drug = result.fetchone()
            if drug:
                drug_info.append(drug)
        
        # Simple interaction check (in real app, this would use a comprehensive drug interaction database)
        interactions = []
        if len(drug_info) > 1:
            interactions.append({
                "severity": "moderate",
                "message": "Vui lòng tham khảo ý kiến bác sĩ trước khi sử dụng nhiều loại thuốc cùng lúc.",
                "drugs": [drug.name for drug in drug_info]
            })
        
        return {
            "drugs_found": len(drug_info),
            "total_drugs_checked": len(drug_list),
            "interactions": interactions,
            "recommendation": (
                "Hãy thông báo cho bác sĩ hoặc dược sĩ về tất cả các loại thuốc bạn đang sử dụng."
            )
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to check interactions: {str(e)}")

@router.get("/health-tips")
async def get_health_tips(
    category: Optional[str] = Query(None, description="Health tip category"),
    limit: int = Query(5, ge=1, le=20)
):
    """Get general health tips"""
    try:
        # Static health tips (in real app, this could come from database)
        health_tips = [
            {
                "category": "general",
                "title": "Uống đủ nước",
                "content": "Uống ít nhất 2 lít nước mỗi ngày để duy trì sức khỏe tốt.",
                "importance": "high"
            },
            {
                "category": "nutrition",
                "title": "Ăn nhiều rau xanh",
                "content": "Rau xanh cung cấp vitamin và khoáng chất cần thiết cho cơ thể.",
                "importance": "high"
            },
            {
                "category": "exercise",
                "title": "Tập thể dục đều đặn",
                "content": "Tập thể dục ít nhất 30 phút mỗi ngày để duy trì sức khỏe tim mạch.",
                "importance": "medium"
            },
            {
                "category": "sleep",
                "title": "Ngủ đủ giấc",
                "content": "Ngủ 7-8 tiếng mỗi đêm để cơ thể có thời gian phục hồi và tái tạo.",
                "importance": "high"
            },
            {
                "category": "mental",
                "title": "Quản lý stress",
                "content": "Tìm cách thư giãn và quản lý stress để duy trì sức khỏe tinh thần tốt.",
                "importance": "medium"
            }
        ]
        
        filtered_tips = health_tips
        if category:
            filtered_tips = [tip for tip in health_tips if tip["category"] == category]
        
        return {
            "tips": filtered_tips[:limit],
            "total_available": len(filtered_tips),
            "categories": list(set(tip["category"] for tip in health_tips))
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get health tips: {str(e)}")