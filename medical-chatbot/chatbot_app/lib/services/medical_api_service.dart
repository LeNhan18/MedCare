import 'dart:convert';
import 'package:http/http.dart' as http;
import '../models/medical_models.dart';

class MedicalApiService {
  static const String _baseUrl =
      'http://localhost:8000/api'; // Thay đổi theo server của bạn

  static const Map<String, String> _headers = {
    'Content-Type': 'application/json',
    'Accept': 'application/json',
  };

  Future<MedicalResponse> analyzeIntent(String message) async {
    try {
      final response = await http.post(
        Uri.parse('$_baseUrl/analyze-intent'),
        headers: _headers,
        body: jsonEncode({'message': message}),
      );

      if (response.statusCode == 200) {
        final data = jsonDecode(response.body);
        return MedicalResponse.fromJson(data);
      } else {
        throw Exception('Failed to analyze intent: ${response.statusCode}');
      }
    } catch (e) {
      // Fallback cho khi không có kết nối
      return _getFallbackResponse(message);
    }
  }

  Future<MedicalResponse> getChatResponse(String message, String intent) async {
    try {
      final response = await http.post(
        Uri.parse('$_baseUrl/chat'),
        headers: _headers,
        body: jsonEncode({'message': message, 'intent': intent}),
      );

      if (response.statusCode == 200) {
        final data = jsonDecode(response.body);
        return MedicalResponse.fromJson(data);
      } else {
        throw Exception('Failed to get chat response: ${response.statusCode}');
      }
    } catch (e) {
      return _getFallbackResponse(message);
    }
  }

  Future<Drug?> getDrugInfo(String drugName) async {
    try {
      final response = await http.get(
        Uri.parse('$_baseUrl/drugs/$drugName'),
        headers: _headers,
      );

      if (response.statusCode == 200) {
        final data = jsonDecode(response.body);
        return Drug.fromJson(data);
      } else if (response.statusCode == 404) {
        return null;
      } else {
        throw Exception('Failed to get drug info: ${response.statusCode}');
      }
    } catch (e) {
      return null;
    }
  }

  Future<List<Drug>> searchDrugs(String query) async {
    try {
      final response = await http.get(
        Uri.parse('$_baseUrl/drugs/search?q=$query'),
        headers: _headers,
      );

      if (response.statusCode == 200) {
        final data = jsonDecode(response.body) as List;
        return data.map((json) => Drug.fromJson(json)).toList();
      } else {
        throw Exception('Failed to search drugs: ${response.statusCode}');
      }
    } catch (e) {
      return [];
    }
  }

  Future<List<Symptom>> analyzeSymptoms(String description) async {
    try {
      final response = await http.post(
        Uri.parse('$_baseUrl/symptoms/analyze'),
        headers: _headers,
        body: jsonEncode({'description': description}),
      );

      if (response.statusCode == 200) {
        final data = jsonDecode(response.body) as List;
        return data.map((json) => Symptom.fromJson(json)).toList();
      } else {
        throw Exception('Failed to analyze symptoms: ${response.statusCode}');
      }
    } catch (e) {
      return [];
    }
  }

  MedicalResponse _getFallbackResponse(String message) {
    final lowerMessage = message.toLowerCase();

    // Emergency detection
    if (_isEmergency(lowerMessage)) {
      return MedicalResponse(
        response: '''🚨 TÌNH HUỐNG KHẨN CẤP ĐƯỢC PHÁT HIỆN!

Vui lòng:
1. Gọi 115 ngay lập tức
2. Đến bệnh viện gần nhất
3. Không tự điều trị

Điều này chỉ là hệ thống hỗ trợ, không thể thay thế chăm sóc y tế khẩn cấp.''',
        intent: 'emergency',
        confidence: 0.95,
        isEmergency: true,
        suggestions: ['Gọi 115', 'Tìm bệnh viện gần nhất', 'Liên hệ bác sĩ'],
      );
    }

    // Greeting detection
    if (_isGreeting(lowerMessage)) {
      return MedicalResponse(
        response: '''👋 Xin chào! Tôi là trợ lý y tế AI.

Tôi có thể giúp bạn:
• Tư vấn về triệu chứng
• Thông tin về thuốc
• Câu hỏi sức khỏe tổng quát
• Hướng dẫn sơ cứu

Bạn cần hỗ trợ gì?''',
        intent: 'greeting',
        confidence: 0.90,
        suggestions: [
          'Hỏi về triệu chứng',
          'Thông tin thuốc',
          'Tư vấn sức khỏe',
        ],
      );
    }

    // Drug question detection
    if (_isDrugQuestion(lowerMessage)) {
      return MedicalResponse(
        response: '''💊 Về câu hỏi thuốc của bạn:

Tôi cần thêm thông tin để tư vấn chính xác:
• Tên thuốc cụ thể?
• Bạn muốn biết về tác dụng, liều lượng hay tác dụng phụ?
• Có đang dùng thuốc khác không?

⚠️ Lưu ý: Luôn tham khảo ý kiến bác sĩ trước khi dùng thuốc.''',
        intent: 'drug_question',
        confidence: 0.75,
        suggestions: [
          'Tác dụng của thuốc',
          'Liều lượng sử dụng',
          'Tác dụng phụ',
        ],
      );
    }

    // Default response
    return MedicalResponse(
      response: '''🤖 Tôi hiểu bạn có câu hỏi về sức khỏe.

Để hỗ trợ tốt hơn, bạn có thể:
• Mô tả rõ hơn triệu chứng
• Đặt câu hỏi cụ thể về thuốc
• Hỏi về vấn đề sức khỏe tổng quát

Tôi ở đây để giúp bạn! 😊''',
      intent: 'unknown',
      confidence: 0.50,
      suggestions: [
        'Tôi bị đau đầu',
        'Thông tin về thuốc',
        'Cách giữ sức khỏe',
      ],
    );
  }

  bool _isEmergency(String message) {
    final emergencyKeywords = [
      'cấp cứu',
      'khẩn cấp',
      'nguy hiểm',
      'đau ngực',
      'khó thở',
      'mất ý thức',
      'chảy máu',
      'sốt cao',
      'co giật',
      'đột quỵ',
      'ngộ độc',
      'dị ứng',
    ];

    return emergencyKeywords.any((keyword) => message.contains(keyword));
  }

  bool _isGreeting(String message) {
    final greetingKeywords = ['xin chào', 'chào', 'hello', 'hi', 'hey'];

    return greetingKeywords.any((keyword) => message.contains(keyword));
  }

  bool _isDrugQuestion(String message) {
    final drugKeywords = [
      'thuốc',
      'paracetamol',
      'aspirin',
      'liều lượng',
      'tác dụng phụ',
      'dùng thuốc',
      'uống thuốc',
    ];

    return drugKeywords.any((keyword) => message.contains(keyword));
  }
}
