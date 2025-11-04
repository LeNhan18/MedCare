enum MessageType { text, image, audio, quick_reply, card, typing }

enum MessageSender { user, bot, system }

enum IntentType {
  symptom_inquiry,
  drug_question,
  emergency,
  dosage_question,
  side_effects,
  general_health,
  greeting,
  unknown,
}

class Message {
  final String id;
  final String content;
  final MessageType type;
  final MessageSender sender;
  final DateTime timestamp;
  final bool isRead;
  final IntentType? intent;
  final double? confidence;
  final Map<String, dynamic>? metadata;
  final List<QuickReply>? quickReplies;

  Message({
    required this.id,
    required this.content,
    required this.type,
    required this.sender,
    required this.timestamp,
    this.isRead = false,
    this.intent,
    this.confidence,
    this.metadata,
    this.quickReplies,
  });

  factory Message.fromJson(Map<String, dynamic> json) {
    return Message(
      id: json['id'],
      content: json['content'],
      type: MessageType.values[json['type']],
      sender: MessageSender.values[json['sender']],
      timestamp: DateTime.parse(json['timestamp']),
      isRead: json['isRead'] ?? false,
      intent: json['intent'] != null ? IntentType.values[json['intent']] : null,
      confidence: json['confidence'],
      metadata: json['metadata'],
      quickReplies:
          json['quickReplies'] != null
              ? (json['quickReplies'] as List)
                  .map((e) => QuickReply.fromJson(e))
                  .toList()
              : null,
    );
  }

  Map<String, dynamic> toJson() {
    return {
      'id': id,
      'content': content,
      'type': type.index,
      'sender': sender.index,
      'timestamp': timestamp.toIso8601String(),
      'isRead': isRead,
      'intent': intent?.index,
      'confidence': confidence,
      'metadata': metadata,
      'quickReplies': quickReplies?.map((e) => e.toJson()).toList(),
    };
  }

  Message copyWith({
    String? id,
    String? content,
    MessageType? type,
    MessageSender? sender,
    DateTime? timestamp,
    bool? isRead,
    IntentType? intent,
    double? confidence,
    Map<String, dynamic>? metadata,
    List<QuickReply>? quickReplies,
  }) {
    return Message(
      id: id ?? this.id,
      content: content ?? this.content,
      type: type ?? this.type,
      sender: sender ?? this.sender,
      timestamp: timestamp ?? this.timestamp,
      isRead: isRead ?? this.isRead,
      intent: intent ?? this.intent,
      confidence: confidence ?? this.confidence,
      metadata: metadata ?? this.metadata,
      quickReplies: quickReplies ?? this.quickReplies,
    );
  }
}

class QuickReply {
  final String id;
  final String title;
  final String? payload;
  final String? imageUrl;

  QuickReply({
    required this.id,
    required this.title,
    this.payload,
    this.imageUrl,
  });

  factory QuickReply.fromJson(Map<String, dynamic> json) {
    return QuickReply(
      id: json['id'],
      title: json['title'],
      payload: json['payload'],
      imageUrl: json['imageUrl'],
    );
  }

  Map<String, dynamic> toJson() {
    return {'id': id, 'title': title, 'payload': payload, 'imageUrl': imageUrl};
  }
}
