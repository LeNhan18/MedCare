"""
Medical AI processing for Vietnamese medical chatbot
"""
import re
import json
from typing import Dict, List, Tuple, Any
import asyncio
from datetime import datetime
from loguru import logger

from app.schemas import MedicalAnalysis, MedicalResponse, IntentType
from app.ml.model_manager import ModelManager

class MedicalAI:
    """Medical AI processor for Vietnamese chatbot"""
    
    def __init__(self):
        self.model_manager = None
        self.emergency_keywords = [
            "cấp cứu", "nguy hiểm", "đau ngực", "khó thở nặng", "bất tỉnh",
            "xuất huyết", "đột quỵ", "tim đập nhanh", "co giật", "sốc",
            "ngộ độc", "tai nạn", "gãy xương", "chảy máu nhiều"
        ]
        
        self.symptom_keywords = [
            "đau", "sốt", "ho", "mệt", "chóng mặt", "buồn nôn", "tiêu chảy",
            "táo bón", "khó thở", "đau đầu", "đau bụng", "khó ngủ", "ngứa",
            "phát ban", "khàn tiếng", "nghẹt mũi", "đau họng"
        ]
        
        self.drug_keywords = [
            "thuốc", "dùng thuốc", "uống thuốc", "liều dùng", "tác dụng phụ",
            "paracetamol", "aspirin", "ibuprofen", "amoxicillin", "kháng sinh"
        ]
    
    def set_model_manager(self, model_manager: ModelManager):
        """Set model manager instance"""
        self.model_manager = model_manager
    
    async def process_message(self, message: str) -> MedicalResponse:
        """Process user message and return medical response"""
        try:
            # Normalize message
            normalized_message = self._normalize_text(message)
            
            # Analyze intent
            analysis = await self._analyze_intent(normalized_message)
            
            # Generate response based on intent
            response = await self._generate_response(normalized_message, analysis)
            
            return response
            
        except Exception as e:
            logger.error(f"Error processing message: {e}")
            return self._get_fallback_response(message)
    
    async def analyze_symptoms(self, symptoms: str) -> MedicalResponse:
        """Analyze symptoms specifically"""
        try:
            normalized_symptoms = self._normalize_text(symptoms)
            
            # Check for emergency first
            is_emergency = await self.check_emergency(symptoms)
            
            if is_emergency:
                return MedicalResponse(
                    message="⚠️ Các triệu chứng bạn mô tả có thể là tình trạng cấp cứu. Hãy đến bệnh viện hoặc gọi 115 ngay lập tức!",
                    analysis=MedicalAnalysis(
                        intent=IntentType.EMERGENCY,
                        confidence=0.9,
                        entities=self._extract_entities(normalized_symptoms),
                        keywords=self._extract_keywords(normalized_symptoms),
                        severity="emergency"
                    ),
                    suggestions=[
                        "Đến bệnh viện gần nhất ngay lập tức",
                        "Gọi số cấp cứu 115",
                        "Không tự ý dùng thuốc khi chưa rõ nguyên nhân"
                    ],
                    quick_replies=[
                        "Tìm bệnh viện gần nhất",
                        "Số điện thoại cấp cứu",
                        "Hỗ trợ khác"
                    ]
                )
            
            # Normal symptom analysis
            entities = self._extract_entities(normalized_symptoms)
            severity = self._assess_severity(normalized_symptoms, entities)
            
            response_message = self._generate_symptom_advice(entities, severity)
            suggestions = self._generate_suggestions(entities, severity)
            
            return MedicalResponse(
                message=response_message,
                analysis=MedicalAnalysis(
                    intent=IntentType.SYMPTOM_CHECK,
                    confidence=0.8,
                    entities=entities,
                    keywords=self._extract_keywords(normalized_symptoms),
                    severity=severity
                ),
                suggestions=suggestions,
                quick_replies=[
                    "Thuốc nào phù hợp?",
                    "Khi nào cần đi khám?",
                    "Cách chăm sóc tại nhà",
                    "Hỏi thêm về triệu chứng khác"
                ],
                recommended_drugs=self._recommend_basic_drugs(entities)
            )
            
        except Exception as e:
            logger.error(f"Error analyzing symptoms: {e}")
            return self._get_fallback_response(symptoms)
    
    async def check_emergency(self, text: str) -> bool:
        """Check if text indicates emergency situation"""
        normalized = self._normalize_text(text).lower()
        
        # Check for direct emergency keywords
        for keyword in self.emergency_keywords:
            if keyword in normalized:
                return True
        
        # Check for severe symptom combinations
        severe_combinations = [
            ["đau ngực", "khó thở"],
            ["bất tỉnh", "không tỉnh"],
            ["chảy máu", "nhiều"],
            ["đau đầu", "dữ dội", "đột ngột"],
            ["sốt", "cao", "co giật"]
        ]
        
        for combo in severe_combinations:
            if all(keyword in normalized for keyword in combo):
                return True
        
        return False
    
    async def _analyze_intent(self, message: str) -> MedicalAnalysis:
        """Analyze user intent from message"""
        try:
            # Use AI model if available
            if self.model_manager and self.model_manager.is_loaded():
                return await self._ai_intent_analysis(message)
            else:
                return self._rule_based_intent_analysis(message)
                
        except Exception as e:
            logger.error(f"Error in intent analysis: {e}")
            return self._rule_based_intent_analysis(message)
    
    async def _ai_intent_analysis(self, message: str) -> MedicalAnalysis:
        """AI-based intent analysis using trained models"""
        try:
            # This would use the loaded BERT model for intent classification
            # For now, use rule-based as fallback
            return self._rule_based_intent_analysis(message)
            
        except Exception as e:
            logger.error(f"AI intent analysis failed: {e}")
            return self._rule_based_intent_analysis(message)
    
    def _rule_based_intent_analysis(self, message: str) -> MedicalAnalysis:
        """Rule-based intent analysis"""
        message_lower = message.lower()
        
        # Check for emergency
        if any(keyword in message_lower for keyword in self.emergency_keywords):
            return MedicalAnalysis(
                intent=IntentType.EMERGENCY,
                confidence=0.9,
                entities=self._extract_entities(message),
                keywords=self._extract_keywords(message),
                severity="emergency"
            )
        
        # Check for drug-related queries
        if any(keyword in message_lower for keyword in self.drug_keywords):
            return MedicalAnalysis(
                intent=IntentType.DRUG_INFO,
                confidence=0.8,
                entities=self._extract_entities(message),
                keywords=self._extract_keywords(message),
                severity="normal"
            )
        
        # Check for symptoms
        if any(keyword in message_lower for keyword in self.symptom_keywords):
            severity = self._assess_severity(message, self._extract_entities(message))
            return MedicalAnalysis(
                intent=IntentType.SYMPTOM_CHECK,
                confidence=0.7,
                entities=self._extract_entities(message),
                keywords=self._extract_keywords(message),
                severity=severity
            )
        
        # Check for appointment-related
        appointment_keywords = ["đặt lịch", "khám bệnh", "bác sĩ", "bệnh viện", "phòng khám"]
        if any(keyword in message_lower for keyword in appointment_keywords):
            return MedicalAnalysis(
                intent=IntentType.APPOINTMENT,
                confidence=0.8,
                entities=self._extract_entities(message),
                keywords=self._extract_keywords(message),
                severity="normal"
            )
        
        # Default to general health
        return MedicalAnalysis(
            intent=IntentType.GENERAL_HEALTH,
            confidence=0.6,
            entities=self._extract_entities(message),
            keywords=self._extract_keywords(message),
            severity="normal"
        )
    
    def _extract_entities(self, text: str) -> List[str]:
        """Extract medical entities from text"""
        entities = []
        text_lower = text.lower()
        
        # Extract symptoms
        for symptom in self.symptom_keywords:
            if symptom in text_lower:
                entities.append(symptom)
        
        # Extract body parts
        body_parts = [
            "đầu", "mắt", "tai", "mũi", "miệng", "cổ", "vai", "tay", "ngực",
            "bụng", "lưng", "chân", "tim", "phổi", "gan", "thận", "da"
        ]
        
        for part in body_parts:
            if part in text_lower:
                entities.append(part)
        
        # Extract drugs
        for drug in self.drug_keywords:
            if drug in text_lower:
                entities.append(drug)
        
        return list(set(entities))  # Remove duplicates
    
    def _extract_keywords(self, text: str) -> List[str]:
        """Extract relevant keywords"""
        # Simple keyword extraction
        words = re.findall(r'\b\w+\b', text.lower())
        
        # Filter meaningful medical words
        medical_words = [
            word for word in words 
            if len(word) > 2 and word not in ['của', 'với', 'và', 'có', 'được', 'cho', 'từ']
        ]
        
        return medical_words[:10]  # Return top 10 keywords
    
    def _assess_severity(self, text: str, entities: List[str]) -> str:
        """Assess severity of symptoms"""
        text_lower = text.lower()
        
        # High severity indicators
        high_severity = [
            "dữ dội", "nghiêm trọng", "không chịu được", "rất đau", "cấp tính",
            "đột ngột", "nhiều", "liên tục", "không dứt"
        ]
        
        if any(indicator in text_lower for indicator in high_severity):
            return "high"
        
        # Check for multiple symptoms
        if len(entities) >= 3:
            return "high"
        
        # Medium severity indicators
        medium_severity = [
            "khá đau", "hơi", "thỉnh thoảng", "đôi khi", "vừa phải"
        ]
        
        if any(indicator in text_lower for indicator in medium_severity):
            return "normal"
        
        return "normal"
    
    async def _generate_response(self, message: str, analysis: MedicalAnalysis) -> MedicalResponse:
        """Generate response based on analysis"""
        
        if analysis.intent == IntentType.EMERGENCY:
            return self._handle_emergency_response(message, analysis)
        elif analysis.intent == IntentType.SYMPTOM_CHECK:
            return self._handle_symptom_response(message, analysis)
        elif analysis.intent == IntentType.DRUG_INFO:
            return self._handle_drug_response(message, analysis)
        elif analysis.intent == IntentType.APPOINTMENT:
            return self._handle_appointment_response(message, analysis)
        else:
            return self._handle_general_response(message, analysis)
    
    def _handle_emergency_response(self, message: str, analysis: MedicalAnalysis) -> MedicalResponse:
        """Handle emergency responses"""
        return MedicalResponse(
            message="⚠️ Tình trạng bạn mô tả có thể nghiêm trọng. Vui lòng liên hệ ngay với cơ sở y tế hoặc gọi 115!",
            analysis=analysis,
            suggestions=[
                "Gọi số cấp cứu 115 ngay lập tức",
                "Đến bệnh viện gần nhất",
                "Liên hệ bác sĩ gia đình",
                "Không tự ý dùng thuốc"
            ],
            quick_replies=[
                "Số điện thoại cấp cứu",
                "Bệnh viện gần nhất",
                "Hướng dẫn sơ cứu"
            ]
        )
    
    def _handle_symptom_response(self, message: str, analysis: MedicalAnalysis) -> MedicalResponse:
        """Handle symptom check responses"""
        advice = self._generate_symptom_advice(analysis.entities, analysis.severity)
        suggestions = self._generate_suggestions(analysis.entities, analysis.severity)
        drugs = self._recommend_basic_drugs(analysis.entities)
        
        return MedicalResponse(
            message=advice,
            analysis=analysis,
            suggestions=suggestions,
            quick_replies=[
                "Thuốc gì phù hợp?",
                "Khi nào cần đi khám?",
                "Chăm sóc tại nhà",
                "Hỏi thêm"
            ],
            recommended_drugs=drugs
        )
    
    def _handle_drug_response(self, message: str, analysis: MedicalAnalysis) -> MedicalResponse:
        """Handle drug information responses"""
        return MedicalResponse(
            message="Tôi có thể cung cấp thông tin cơ bản về thuốc. Vui lòng cho biết tên thuốc hoặc triệu chứng cần điều trị.",
            analysis=analysis,
            suggestions=[
                "Hỏi về tác dụng của thuốc",
                "Kiểm tra liều dùng",
                "Tác dụng phụ có thể có",
                "Tương tác thuốc"
            ],
            quick_replies=[
                "Paracetamol",
                "Thuốc cảm lạnh",
                "Thuốc đau bụng",
                "Vitamin"
            ]
        )
    
    def _handle_appointment_response(self, message: str, analysis: MedicalAnalysis) -> MedicalResponse:
        """Handle appointment responses"""
        return MedicalResponse(
            message="Tôi có thể hướng dẫn bạn về việc đặt lịch khám bệnh. Bạn cần khám chuyên khoa nào?",
            analysis=analysis,
            suggestions=[
                "Tìm bệnh viện gần nhất",
                "Chọn chuyên khoa phù hợp",
                "Chuẩn bị trước khi khám",
                "Hỏi về chi phí khám"
            ],
            quick_replies=[
                "Nội khoa",
                "Ngoại khoa", 
                "Sản phụ khoa",
                "Nhi khoa"
            ]
        )
    
    def _handle_general_response(self, message: str, analysis: MedicalAnalysis) -> MedicalResponse:
        """Handle general health responses"""
        return MedicalResponse(
            message="Chào bạn! Tôi là trợ lý y tế ảo. Tôi có thể giúp bạn kiểm tra triệu chứng, tư vấn về thuốc, và cung cấp thông tin sức khỏe. Bạn cần hỗ trợ gì?",
            analysis=analysis,
            suggestions=[
                "Kiểm tra triệu chứng",
                "Hỏi về thuốc",
                "Tư vấn sức khỏe",
                "Đặt lịch khám bệnh"
            ],
            quick_replies=[
                "Tôi bị đau đầu",
                "Thuốc cảm lạnh",
                "Mẹo sức khỏe",
                "Tìm bệnh viện"
            ]
        )
    
    def _generate_symptom_advice(self, entities: List[str], severity: str) -> str:
        """Generate advice based on symptoms"""
        if "sốt" in entities:
            if severity == "high":
                return "Sốt cao có thể nghiêm trọng. Bạn nên uống nhiều nước, nghỉ ngơi và cân nhắc dùng thuốc hạ sốt như Paracetamol. Nếu sốt trên 39°C hoặc kéo dài, hãy đi khám ngay."
            else:
                return "Sốt nhẹ thường do nhiễm trùng. Bạn nên nghỉ ngơi, uống nhiều nước và có thể dùng Paracetamol theo hướng dẫn."
        
        if "đau đầu" in entities:
            return "Đau đầu có nhiều nguyên nhân. Bạn nên nghỉ ngơi trong môi trường yên tĩnh, uống đủ nước và có thể dùng thuốc giảm đau nhẹ."
        
        if "ho" in entities:
            return "Ho có thể do nhiều nguyên nhân. Bạn nên uống nhiều nước ấm, tránh khói bụi và không khí lạnh. Nếu ho kéo dài hoặc có máu, hãy đi khám."
        
        return "Dựa trên triệu chứng bạn mô tả, tôi khuyên bạn nên nghỉ ngơi đủ, uống nhiều nước và theo dõi tình trạng. Nếu triệu chứng không cải thiện hoặc tệ hơn, hãy tham khảo ý kiến bác sĩ."
    
    def _generate_suggestions(self, entities: List[str], severity: str) -> List[str]:
        """Generate suggestions based on entities and severity"""
        suggestions = [
            "Nghỉ ngơi đầy đủ",
            "Uống nhiều nước",
            "Ăn nhẹ, dễ tiêu"
        ]
        
        if severity == "high":
            suggestions.extend([
                "Đi khám bác sĩ sớm",
                "Theo dõi triệu chứng chặt chẽ",
                "Không tự ý dùng thuốc mạnh"
            ])
        else:
            suggestions.extend([
                "Quan sát trong 24-48 giờ",
                "Có thể dùng thuốc không kê đơn",
                "Đi khám nếu không cải thiện"
            ])
        
        return suggestions
    
    def _recommend_basic_drugs(self, entities: List[str]) -> List[str]:
        """Recommend basic over-the-counter drugs"""
        drugs = []
        
        if any(symptom in entities for symptom in ["sốt", "đau đầu", "đau"]):
            drugs.append("Paracetamol")
        
        if "ho" in entities:
            drugs.extend(["Thuốc ho", "Mật ong"])
        
        if any(symptom in entities for symptom in ["buồn nôn", "đau bụng"]):
            drugs.append("Thuốc đau bụng")
        
        if not drugs:
            drugs = ["Vitamin C", "Nước muối sinh lý"]
        
        return drugs[:3]  # Return max 3 recommendations
    
    def _normalize_text(self, text: str) -> str:
        """Normalize Vietnamese text"""
        # Basic text normalization
        text = text.lower().strip()
        
        # Remove extra spaces
        text = re.sub(r'\s+', ' ', text)
        
        # Handle common Vietnamese abbreviations
        replacements = {
            "k": "không",
            "ko": "không", 
            "dc": "được",
            "cx": "cũng"
        }
        
        for abbr, full in replacements.items():
            text = text.replace(f" {abbr} ", f" {full} ")
        
        return text
    
    def _get_fallback_response(self, message: str) -> MedicalResponse:
        """Generate fallback response when AI processing fails"""
        return MedicalResponse(
            message="Xin lỗi, tôi đang gặp sự cố kỹ thuật. Tuy nhiên, tôi khuyên bạn nên tham khảo ý kiến bác sĩ nếu bạn có bất kỳ lo ngại nào về sức khỏe.",
            analysis=MedicalAnalysis(
                intent=IntentType.UNKNOWN,
                confidence=0.5,
                entities=[],
                keywords=[],
                severity="normal"
            ),
            suggestions=[
                "Tham khảo ý kiến bác sĩ",
                "Gọi đường dây tư vấn y tế",
                "Đến phòng khám gần nhất"
            ],
            quick_replies=[
                "Thử lại",
                "Hỗ trợ khác",
                "Liên hệ bác sĩ"
            ]
        )