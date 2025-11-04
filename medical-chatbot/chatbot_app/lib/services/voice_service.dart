import 'package:speech_to_text/speech_to_text.dart' as stt;
import 'package:flutter_tts/flutter_tts.dart';

class VoiceService {
  late stt.SpeechToText _speechToText;
  late FlutterTts _flutterTts;

  bool _isListening = false;
  bool _isAvailable = false;
  bool _isSpeaking = false;

  String _recognizedWords = '';

  bool get isListening => _isListening;
  bool get isAvailable => _isAvailable;
  bool get isSpeaking => _isSpeaking;
  String get recognizedWords => _recognizedWords;

  Future<void> initialize() async {
    _speechToText = stt.SpeechToText();
    _flutterTts = FlutterTts();

    // Initialize Speech to Text
    _isAvailable = await _speechToText.initialize(
      onStatus: _onSpeechStatus,
      onError: _onSpeechError,
    );

    // Configure Text to Speech
    await _configureTts();
  }

  Future<void> _configureTts() async {
    await _flutterTts.setLanguage('vi-VN'); // Vietnamese
    await _flutterTts.setSpeechRate(0.5);
    await _flutterTts.setVolume(0.8);
    await _flutterTts.setPitch(1.0);

    _flutterTts.setStartHandler(() {
      _isSpeaking = true;
    });

    _flutterTts.setCompletionHandler(() {
      _isSpeaking = false;
    });

    _flutterTts.setErrorHandler((message) {
      _isSpeaking = false;
      print('TTS Error: $message');
    });
  }

  Future<void> startListening({
    required Function(String) onResult,
    String localeId = 'vi-VN',
  }) async {
    if (!_isAvailable || _isListening) return;

    _recognizedWords = '';

    await _speechToText.listen(
      onResult: (result) {
        _recognizedWords = result.recognizedWords;
        onResult(_recognizedWords);

        if (result.finalResult) {
          stopListening();
        }
      },
      localeId: localeId,
      listenFor: const Duration(seconds: 30),
      pauseFor: const Duration(seconds: 3),
      cancelOnError: true,
      partialResults: true,
    );
  }

  Future<void> stopListening() async {
    if (_isListening) {
      await _speechToText.stop();
    }
  }

  Future<void> speak(String text) async {
    if (_isSpeaking) {
      await stop();
    }

    await _flutterTts.speak(text);
  }

  Future<void> stop() async {
    await _flutterTts.stop();
    _isSpeaking = false;
  }

  void _onSpeechStatus(String status) {
    _isListening = status == 'listening';
  }

  void _onSpeechError(dynamic error) {
    _isListening = false;
    print('Speech recognition error: $error');
  }

  Future<List<String>> getAvailableLanguages() async {
    final locales = await _speechToText.locales();
    return locales.map((locale) => locale.localeId).toList();
  }

  Future<void> dispose() async {
    await stopListening();
    await stop();
  }
}
