class MedicalResponse {
  final String response;
  final String intent;
  final double confidence;
  final List<String>? suggestions;
  final Map<String, dynamic>? metadata;
  final bool isEmergency;

  MedicalResponse({
    required this.response,
    required this.intent,
    required this.confidence,
    this.suggestions,
    this.metadata,
    this.isEmergency = false,
  });

  factory MedicalResponse.fromJson(Map<String, dynamic> json) {
    return MedicalResponse(
      response: json['response'],
      intent: json['intent'],
      confidence: json['confidence'],
      suggestions:
          json['suggestions'] != null
              ? List<String>.from(json['suggestions'])
              : null,
      metadata: json['metadata'],
      isEmergency: json['isEmergency'] ?? false,
    );
  }

  Map<String, dynamic> toJson() {
    return {
      'response': response,
      'intent': intent,
      'confidence': confidence,
      'suggestions': suggestions,
      'metadata': metadata,
      'isEmergency': isEmergency,
    };
  }
}

class Drug {
  final String name;
  final String description;
  final String dosage;
  final List<String> sideEffects;
  final List<String> interactions;
  final String? imageUrl;

  Drug({
    required this.name,
    required this.description,
    required this.dosage,
    this.sideEffects = const [],
    this.interactions = const [],
    this.imageUrl,
  });

  factory Drug.fromJson(Map<String, dynamic> json) {
    return Drug(
      name: json['name'],
      description: json['description'],
      dosage: json['dosage'],
      sideEffects: List<String>.from(json['sideEffects'] ?? []),
      interactions: List<String>.from(json['interactions'] ?? []),
      imageUrl: json['imageUrl'],
    );
  }

  Map<String, dynamic> toJson() {
    return {
      'name': name,
      'description': description,
      'dosage': dosage,
      'sideEffects': sideEffects,
      'interactions': interactions,
      'imageUrl': imageUrl,
    };
  }
}

class Symptom {
  final String name;
  final String description;
  final String severity;
  final List<String> possibleCauses;
  final List<String> recommendations;

  Symptom({
    required this.name,
    required this.description,
    required this.severity,
    this.possibleCauses = const [],
    this.recommendations = const [],
  });

  factory Symptom.fromJson(Map<String, dynamic> json) {
    return Symptom(
      name: json['name'],
      description: json['description'],
      severity: json['severity'],
      possibleCauses: List<String>.from(json['possibleCauses'] ?? []),
      recommendations: List<String>.from(json['recommendations'] ?? []),
    );
  }

  Map<String, dynamic> toJson() {
    return {
      'name': name,
      'description': description,
      'severity': severity,
      'possibleCauses': possibleCauses,
      'recommendations': recommendations,
    };
  }
}
