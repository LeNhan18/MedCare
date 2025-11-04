import 'dart:convert';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:sqflite/sqflite.dart';
import 'package:path/path.dart';
import '../models/message.dart';
import '../models/chat_session.dart';
import '../models/user.dart';

class DatabaseService {
  static Database? _database;
  static const String _dbName = 'medchat.db';
  static const int _dbVersion = 1;

  Future<Database> get database async {
    _database ??= await _initDatabase();
    return _database!;
  }

  Future<Database> _initDatabase() async {
    String path = join(await getDatabasesPath(), _dbName);

    return await openDatabase(
      path,
      version: _dbVersion,
      onCreate: _createTables,
      onUpgrade: _upgradeTables,
    );
  }

  Future<void> _createTables(Database db, int version) async {
    // Users table
    await db.execute('''
      CREATE TABLE users (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        email TEXT NOT NULL,
        avatar_url TEXT,
        created_at TEXT NOT NULL,
        preferences TEXT
      )
    ''');

    // Chat sessions table
    await db.execute('''
      CREATE TABLE chat_sessions (
        id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        title TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        is_active INTEGER DEFAULT 1,
        metadata TEXT,
        FOREIGN KEY (user_id) REFERENCES users (id)
      )
    ''');

    // Messages table
    await db.execute('''
      CREATE TABLE messages (
        id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL,
        content TEXT NOT NULL,
        type INTEGER NOT NULL,
        sender INTEGER NOT NULL,
        timestamp TEXT NOT NULL,
        is_read INTEGER DEFAULT 0,
        intent INTEGER,
        confidence REAL,
        metadata TEXT,
        quick_replies TEXT,
        FOREIGN KEY (session_id) REFERENCES chat_sessions (id)
      )
    ''');

    // Create indexes
    await db.execute(
      'CREATE INDEX idx_messages_session_id ON messages(session_id)',
    );
    await db.execute(
      'CREATE INDEX idx_messages_timestamp ON messages(timestamp)',
    );
    await db.execute(
      'CREATE INDEX idx_sessions_user_id ON chat_sessions(user_id)',
    );
  }

  Future<void> _upgradeTables(
    Database db,
    int oldVersion,
    int newVersion,
  ) async {
    // Handle database upgrades here
  }

  // User operations
  Future<void> saveUser(User user) async {
    final db = await database;
    await db.insert('users', {
      'id': user.id,
      'name': user.name,
      'email': user.email,
      'avatar_url': user.avatarUrl,
      'created_at': user.createdAt.toIso8601String(),
      'preferences':
          user.preferences != null ? jsonEncode(user.preferences) : null,
    }, conflictAlgorithm: ConflictAlgorithm.replace);
  }

  Future<User?> getUser(String id) async {
    final db = await database;
    final results = await db.query(
      'users',
      where: 'id = ?',
      whereArgs: [id],
      limit: 1,
    );

    if (results.isEmpty) return null;

    final row = results.first;
    return User(
      id: row['id'] as String,
      name: row['name'] as String,
      email: row['email'] as String,
      avatarUrl: row['avatar_url'] as String?,
      createdAt: DateTime.parse(row['created_at'] as String),
      preferences:
          row['preferences'] != null
              ? jsonDecode(row['preferences'] as String)
              : null,
    );
  }

  // Chat session operations
  Future<void> saveChatSession(ChatSession session) async {
    final db = await database;
    await db.insert('chat_sessions', {
      'id': session.id,
      'user_id': session.userId,
      'title': session.title,
      'created_at': session.createdAt.toIso8601String(),
      'updated_at': session.updatedAt.toIso8601String(),
      'is_active': session.isActive ? 1 : 0,
      'metadata':
          session.metadata != null ? jsonEncode(session.metadata) : null,
    }, conflictAlgorithm: ConflictAlgorithm.replace);
  }

  Future<ChatSession?> getChatSession(String id) async {
    final db = await database;
    final results = await db.query(
      'chat_sessions',
      where: 'id = ?',
      whereArgs: [id],
      limit: 1,
    );

    if (results.isEmpty) return null;

    final row = results.first;
    final messageIds = await _getMessageIdsForSession(id);

    return ChatSession(
      id: row['id'] as String,
      userId: row['user_id'] as String,
      title: row['title'] as String,
      createdAt: DateTime.parse(row['created_at'] as String),
      updatedAt: DateTime.parse(row['updated_at'] as String),
      isActive: (row['is_active'] as int) == 1,
      messageIds: messageIds,
      metadata:
          row['metadata'] != null
              ? jsonDecode(row['metadata'] as String)
              : null,
    );
  }

  Future<List<ChatSession>> getChatSessionsForUser(String userId) async {
    final db = await database;
    final results = await db.query(
      'chat_sessions',
      where: 'user_id = ? AND is_active = 1',
      whereArgs: [userId],
      orderBy: 'updated_at DESC',
    );

    List<ChatSession> sessions = [];
    for (var row in results) {
      final messageIds = await _getMessageIdsForSession(row['id'] as String);

      sessions.add(
        ChatSession(
          id: row['id'] as String,
          userId: row['user_id'] as String,
          title: row['title'] as String,
          createdAt: DateTime.parse(row['created_at'] as String),
          updatedAt: DateTime.parse(row['updated_at'] as String),
          isActive: (row['is_active'] as int) == 1,
          messageIds: messageIds,
          metadata:
              row['metadata'] != null
                  ? jsonDecode(row['metadata'] as String)
                  : null,
        ),
      );
    }

    return sessions;
  }

  Future<List<String>> _getMessageIdsForSession(String sessionId) async {
    final db = await database;
    final results = await db.query(
      'messages',
      columns: ['id'],
      where: 'session_id = ?',
      whereArgs: [sessionId],
      orderBy: 'timestamp ASC',
    );

    return results.map((row) => row['id'] as String).toList();
  }

  // Message operations
  Future<void> saveMessage(Message message, String sessionId) async {
    final db = await database;
    await db.insert('messages', {
      'id': message.id,
      'session_id': sessionId,
      'content': message.content,
      'type': message.type.index,
      'sender': message.sender.index,
      'timestamp': message.timestamp.toIso8601String(),
      'is_read': message.isRead ? 1 : 0,
      'intent': message.intent?.index,
      'confidence': message.confidence,
      'metadata':
          message.metadata != null ? jsonEncode(message.metadata) : null,
      'quick_replies':
          message.quickReplies != null
              ? jsonEncode(
                message.quickReplies!.map((e) => e.toJson()).toList(),
              )
              : null,
    }, conflictAlgorithm: ConflictAlgorithm.replace);
  }

  Future<List<Message>> getMessagesForSession(String sessionId) async {
    final db = await database;
    final results = await db.query(
      'messages',
      where: 'session_id = ?',
      whereArgs: [sessionId],
      orderBy: 'timestamp ASC',
    );

    return results.map((row) {
      return Message(
        id: row['id'] as String,
        content: row['content'] as String,
        type: MessageType.values[row['type'] as int],
        sender: MessageSender.values[row['sender'] as int],
        timestamp: DateTime.parse(row['timestamp'] as String),
        isRead: (row['is_read'] as int) == 1,
        intent:
            row['intent'] != null
                ? IntentType.values[row['intent'] as int]
                : null,
        confidence: row['confidence'] as double?,
        metadata:
            row['metadata'] != null
                ? jsonDecode(row['metadata'] as String)
                : null,
        quickReplies:
            row['quick_replies'] != null
                ? (jsonDecode(row['quick_replies'] as String) as List)
                    .map((e) => QuickReply.fromJson(e))
                    .toList()
                : null,
      );
    }).toList();
  }

  Future<void> markMessageAsRead(String messageId) async {
    final db = await database;
    await db.update(
      'messages',
      {'is_read': 1},
      where: 'id = ?',
      whereArgs: [messageId],
    );
  }

  Future<void> deleteChatSession(String sessionId) async {
    final db = await database;
    await db.transaction((txn) async {
      // Delete messages first
      await txn.delete(
        'messages',
        where: 'session_id = ?',
        whereArgs: [sessionId],
      );

      // Then delete session
      await txn.delete(
        'chat_sessions',
        where: 'id = ?',
        whereArgs: [sessionId],
      );
    });
  }

  Future<void> clearAllData() async {
    final db = await database;
    await db.transaction((txn) async {
      await txn.delete('messages');
      await txn.delete('chat_sessions');
      await txn.delete('users');
    });
  }
}

class PreferencesService {
  static const String _keyCurrentUserId = 'current_user_id';
  static const String _keyCurrentSessionId = 'current_session_id';
  static const String _keyThemeMode = 'theme_mode';
  static const String _keyLanguage = 'language';
  static const String _keyNotificationsEnabled = 'notifications_enabled';
  static const String _keyVoiceEnabled = 'voice_enabled';

  Future<void> setCurrentUserId(String userId) async {
    final prefs = await SharedPreferences.getInstance();
    await prefs.setString(_keyCurrentUserId, userId);
  }

  Future<String?> getCurrentUserId() async {
    final prefs = await SharedPreferences.getInstance();
    return prefs.getString(_keyCurrentUserId);
  }

  Future<void> setCurrentSessionId(String sessionId) async {
    final prefs = await SharedPreferences.getInstance();
    await prefs.setString(_keyCurrentSessionId, sessionId);
  }

  Future<String?> getCurrentSessionId() async {
    final prefs = await SharedPreferences.getInstance();
    return prefs.getString(_keyCurrentSessionId);
  }

  Future<void> setThemeMode(String themeMode) async {
    final prefs = await SharedPreferences.getInstance();
    await prefs.setString(_keyThemeMode, themeMode);
  }

  Future<String> getThemeMode() async {
    final prefs = await SharedPreferences.getInstance();
    return prefs.getString(_keyThemeMode) ?? 'system';
  }

  Future<void> setLanguage(String language) async {
    final prefs = await SharedPreferences.getInstance();
    await prefs.setString(_keyLanguage, language);
  }

  Future<String> getLanguage() async {
    final prefs = await SharedPreferences.getInstance();
    return prefs.getString(_keyLanguage) ?? 'vi';
  }

  Future<void> setNotificationsEnabled(bool enabled) async {
    final prefs = await SharedPreferences.getInstance();
    await prefs.setBool(_keyNotificationsEnabled, enabled);
  }

  Future<bool> getNotificationsEnabled() async {
    final prefs = await SharedPreferences.getInstance();
    return prefs.getBool(_keyNotificationsEnabled) ?? true;
  }

  Future<void> setVoiceEnabled(bool enabled) async {
    final prefs = await SharedPreferences.getInstance();
    await prefs.setBool(_keyVoiceEnabled, enabled);
  }

  Future<bool> getVoiceEnabled() async {
    final prefs = await SharedPreferences.getInstance();
    return prefs.getBool(_keyVoiceEnabled) ?? false;
  }

  Future<void> clearAll() async {
    final prefs = await SharedPreferences.getInstance();
    await prefs.clear();
  }
}
