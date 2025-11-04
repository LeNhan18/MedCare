import 'package:intl/intl.dart';

class AppUtils {
  static String formatTimestamp(DateTime timestamp) {
    final now = DateTime.now();
    final today = DateTime(now.year, now.month, now.day);
    final yesterday = today.subtract(const Duration(days: 1));
    final messageDate = DateTime(
      timestamp.year,
      timestamp.month,
      timestamp.day,
    );

    if (messageDate == today) {
      return DateFormat('HH:mm').format(timestamp);
    } else if (messageDate == yesterday) {
      return 'Hôm qua ${DateFormat('HH:mm').format(timestamp)}';
    } else if (now.difference(timestamp).inDays < 7) {
      return DateFormat('EEEE HH:mm', 'vi_VN').format(timestamp);
    } else {
      return DateFormat('dd/MM/yyyy HH:mm').format(timestamp);
    }
  }

  static String formatRelativeTime(DateTime timestamp) {
    final now = DateTime.now();
    final difference = now.difference(timestamp);

    if (difference.inMinutes < 1) {
      return 'Vừa xong';
    } else if (difference.inMinutes < 60) {
      return '${difference.inMinutes} phút trước';
    } else if (difference.inHours < 24) {
      return '${difference.inHours} giờ trước';
    } else if (difference.inDays < 7) {
      return '${difference.inDays} ngày trước';
    } else {
      return DateFormat('dd/MM/yyyy').format(timestamp);
    }
  }

  static String truncateText(String text, int maxLength) {
    if (text.length <= maxLength) return text;
    return '${text.substring(0, maxLength)}...';
  }

  static String formatConfidence(double confidence) {
    return '${(confidence * 100).toStringAsFixed(0)}%';
  }

  static String getIntentDisplayName(String intent) {
    switch (intent) {
      case 'symptom_inquiry':
        return 'Hỏi triệu chứng';
      case 'drug_question':
        return 'Hỏi về thuốc';
      case 'emergency':
        return 'Khẩn cấp';
      case 'dosage_question':
        return 'Hỏi liều lượng';
      case 'side_effects':
        return 'Tác dụng phụ';
      case 'general_health':
        return 'Sức khỏe tổng quát';
      case 'greeting':
        return 'Chào hỏi';
      default:
        return 'Không xác định';
    }
  }

  static bool isEmergencyIntent(String intent) {
    return intent == 'emergency';
  }

  static String sanitizeInput(String input) {
    return input.trim().replaceAll(RegExp(r'\s+'), ' ');
  }

  static bool isValidEmail(String email) {
    return RegExp(r'^[\w-\.]+@([\w-]+\.)+[\w-]{2,4}$').hasMatch(email);
  }

  static String generateSessionId() {
    return DateTime.now().millisecondsSinceEpoch.toString();
  }

  static String getGreetingByTime() {
    final hour = DateTime.now().hour;

    if (hour < 12) {
      return 'Chào buổi sáng! 🌅';
    } else if (hour < 17) {
      return 'Chào buổi chiều! ☀️';
    } else {
      return 'Chào buổi tối! 🌙';
    }
  }

  static List<String> getQuickReplySuggestions(String intent) {
    switch (intent) {
      case 'symptom_inquiry':
        return ['Tôi bị đau đầu', 'Tôi bị sốt', 'Tôi bị ho', 'Tôi bị đau bụng'];
      case 'drug_question':
        return [
          'Thông tin về Paracetamol',
          'Cách dùng thuốc',
          'Tác dụng phụ',
          'Liều lượng an toàn',
        ];
      case 'general_health':
        return [
          'Cách giữ sức khỏe',
          'Dinh dưỡng hằng ngày',
          'Tập thể dục',
          'Chế độ ăn uống',
        ];
      default:
        return [
          'Tôi cần tư vấn',
          'Hỏi về triệu chứng',
          'Thông tin thuốc',
          'Sức khỏe tổng quát',
        ];
    }
  }

  static String getEmergencyMessage() {
    return '''🚨 TÌNH HUỐNG KHẨN CẤP!

Hãy gọi ngay:
• 115 - Cấp cứu
• 113 - Công an
• 114 - Phòng cháy chữa cháy

Hoặc đến bệnh viện gần nhất!

⚠️ Ứng dụng này chỉ hỗ trợ tư vấn, không thể thay thế việc cấp cứu y tế.''';
  }

  static double calculateTextHeight(
    String text,
    double fontSize,
    double maxWidth,
  ) {
    // Rough estimation - you might want to use a more precise method
    final charactersPerLine = (maxWidth / (fontSize * 0.6)).floor();
    final lines = (text.length / charactersPerLine).ceil();
    return lines * fontSize * 1.4; // 1.4 is line height multiplier
  }

  static bool containsVietnamese(String text) {
    return RegExp(
      r'[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]',
    ).hasMatch(text.toLowerCase());
  }
}
