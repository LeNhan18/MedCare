import 'package:flutter/material.dart';
import 'package:uuid/uuid.dart';
import '../models/message.dart';
import '../models/chat_session.dart';
import '../services/medical_api_service.dart';
import '../services/database_service.dart';

class ChatProvider with ChangeNotifier {
  final MedicalApiService _apiService = MedicalApiService();
  final DatabaseService _databaseService = DatabaseService();
  final Uuid _uuid = const Uuid();

  List<Message> _messages = [];
  List<ChatSession> _sessions = [];
  ChatSession? _currentSession;
  bool _isLoading = false;
  bool _isTyping = false;
  String? _error;

  List<Message> get messages => _messages;
  List<ChatSession> get sessions => _sessions;
  ChatSession? get currentSession => _currentSession;
  bool get isLoading => _isLoading;
  bool get isTyping => _isTyping;
  String? get error => _error;

  Future<void> initialize(String userId) async {
    try {
      _isLoading = true;
      notifyListeners();

      // Load chat sessions
      _sessions = await _databaseService.getChatSessionsForUser(userId);

      // Load current session if exists
      if (_sessions.isNotEmpty) {
        await loadSession(_sessions.first.id);
      }

      _error = null;
    } catch (e) {
      _error = e.toString();
    } finally {
      _isLoading = false;
      notifyListeners();
    }
  }

  Future<void> createNewSession(String userId, {String? title}) async {
    try {
      final sessionId = _uuid.v4();
      final now = DateTime.now();

      final session = ChatSession(
        id: sessionId,
        userId: userId,
        title: title ?? 'Cuộc trò chuyện mới',
        createdAt: now,
        updatedAt: now,
      );

      await _databaseService.saveChatSession(session);

      _sessions.insert(0, session);
      _currentSession = session;
      _messages.clear();

      notifyListeners();
    } catch (e) {
      _error = e.toString();
      notifyListeners();
    }
  }

  Future<void> loadSession(String sessionId) async {
    try {
      _isLoading = true;
      notifyListeners();

      _currentSession = await _databaseService.getChatSession(sessionId);

      if (_currentSession != null) {
        _messages = await _databaseService.getMessagesForSession(sessionId);
      }

      _error = null;
    } catch (e) {
      _error = e.toString();
    } finally {
      _isLoading = false;
      notifyListeners();
    }
  }

  Future<void> sendMessage(
    String content, {
    MessageType type = MessageType.text,
  }) async {
    if (_currentSession == null || content.trim().isEmpty) return;

    try {
      // Create user message
      final userMessage = Message(
        id: _uuid.v4(),
        content: content,
        type: type,
        sender: MessageSender.user,
        timestamp: DateTime.now(),
      );

      // Add to UI immediately
      _messages.add(userMessage);
      notifyListeners();

      // Save to database
      await _databaseService.saveMessage(userMessage, _currentSession!.id);

      // Show typing indicator
      _isTyping = true;
      notifyListeners();

      // Get bot response
      await _getBotResponse(content);
    } catch (e) {
      _error = e.toString();
      notifyListeners();
    } finally {
      _isTyping = false;
      notifyListeners();
    }
  }

  Future<void> _getBotResponse(String userMessage) async {
    try {
      // Analyze intent first
      final response = await _apiService.analyzeIntent(userMessage);

      // Create bot message
      final botMessage = Message(
        id: _uuid.v4(),
        content: response.response,
        type: MessageType.text,
        sender: MessageSender.bot,
        timestamp: DateTime.now(),
        intent: IntentType.values.firstWhere(
          (intent) => intent.name == response.intent,
          orElse: () => IntentType.unknown,
        ),
        confidence: response.confidence,
        quickReplies:
            response.suggestions
                ?.map(
                  (suggestion) => QuickReply(
                    id: _uuid.v4(),
                    title: suggestion,
                    payload: suggestion,
                  ),
                )
                .toList(),
      );

      // Add to UI
      _messages.add(botMessage);
      notifyListeners();

      // Save to database
      await _databaseService.saveMessage(botMessage, _currentSession!.id);

      // Update session timestamp
      if (_currentSession != null) {
        final updatedSession = _currentSession!.copyWith(
          updatedAt: DateTime.now(),
          title: _generateSessionTitle(userMessage),
        );
        await _databaseService.saveChatSession(updatedSession);
        _currentSession = updatedSession;

        // Update in sessions list
        final index = _sessions.indexWhere((s) => s.id == updatedSession.id);
        if (index != -1) {
          _sessions[index] = updatedSession;
        }
      }
    } catch (e) {
      // Add error message
      final errorMessage = Message(
        id: _uuid.v4(),
        content: 'Xin lỗi, đã có lỗi xảy ra. Vui lòng thử lại sau.',
        type: MessageType.text,
        sender: MessageSender.bot,
        timestamp: DateTime.now(),
      );

      _messages.add(errorMessage);
      await _databaseService.saveMessage(errorMessage, _currentSession!.id);

      rethrow;
    }
  }

  String _generateSessionTitle(String firstMessage) {
    if (firstMessage.length <= 30) {
      return firstMessage;
    }
    return '${firstMessage.substring(0, 27)}...';
  }

  Future<void> sendQuickReply(QuickReply quickReply) async {
    await sendMessage(quickReply.title);
  }

  Future<void> deleteSession(String sessionId) async {
    try {
      await _databaseService.deleteChatSession(sessionId);

      _sessions.removeWhere((session) => session.id == sessionId);

      if (_currentSession?.id == sessionId) {
        _currentSession = null;
        _messages.clear();

        if (_sessions.isNotEmpty) {
          await loadSession(_sessions.first.id);
        }
      }

      notifyListeners();
    } catch (e) {
      _error = e.toString();
      notifyListeners();
    }
  }

  void clearError() {
    _error = null;
    notifyListeners();
  }

  Future<void> markMessagesAsRead() async {
    try {
      for (var message in _messages.where((m) => !m.isRead)) {
        await _databaseService.markMessageAsRead(message.id);
      }

      // Update local state
      _messages = _messages.map((m) => m.copyWith(isRead: true)).toList();
      notifyListeners();
    } catch (e) {
      _error = e.toString();
      notifyListeners();
    }
  }

  Future<void> refreshSessions(String userId) async {
    try {
      _sessions = await _databaseService.getChatSessionsForUser(userId);
      notifyListeners();
    } catch (e) {
      _error = e.toString();
      notifyListeners();
    }
  }
}
