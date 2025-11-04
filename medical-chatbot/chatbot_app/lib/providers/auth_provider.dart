import 'package:flutter/material.dart';
import '../models/auth_models.dart';
import '../services/auth_service.dart';

enum AuthState { initial, loading, authenticated, unauthenticated, error }

class AuthProvider with ChangeNotifier {
  final AuthService _authService = AuthService();

  AuthState _state = AuthState.initial;
  AuthUser? _user;
  String? _error;

  AuthState get state => _state;
  AuthUser? get user => _user;
  String? get error => _error;
  bool get isAuthenticated =>
      _state == AuthState.authenticated && _user != null;
  bool get isLoading => _state == AuthState.loading;

  // Initialize authentication state
  Future<void> initialize() async {
    _setState(AuthState.loading);

    try {
      final isLoggedIn = await _authService.isLoggedIn();

      if (isLoggedIn) {
        _user = await _authService.getCurrentUser();
        _setState(AuthState.authenticated);
      } else {
        _setState(AuthState.unauthenticated);
      }
    } catch (e) {
      _setError('Lỗi khởi tạo: ${e.toString()}');
    }
  }

  // Login
  Future<bool> login(LoginRequest request) async {
    _setState(AuthState.loading);

    try {
      final authResponse = await _authService.login(request);
      _user = authResponse.user;
      _setState(AuthState.authenticated);
      return true;
    } catch (e) {
      _setError(e.toString());
      return false;
    }
  }

  // Register
  Future<bool> register(RegisterRequest request) async {
    _setState(AuthState.loading);

    try {
      final authResponse = await _authService.register(request);
      _user = authResponse.user;
      _setState(AuthState.authenticated);
      return true;
    } catch (e) {
      _setError(e.toString());
      return false;
    }
  }

  // Logout
  Future<void> logout() async {
    _setState(AuthState.loading);

    try {
      await _authService.logout();
      _user = null;
      _setState(AuthState.unauthenticated);
    } catch (e) {
      _setError('Lỗi đăng xuất: ${e.toString()}');
      // Still log out locally even if server request fails
      _user = null;
      _setState(AuthState.unauthenticated);
    }
  }

  // Change password
  Future<bool> changePassword(
    String currentPassword,
    String newPassword,
  ) async {
    try {
      await _authService.changePassword(currentPassword, newPassword);
      return true;
    } catch (e) {
      _setError(e.toString());
      return false;
    }
  }

  // Reset password
  Future<bool> resetPassword(String email) async {
    try {
      await _authService.resetPassword(email);
      return true;
    } catch (e) {
      _setError(e.toString());
      return false;
    }
  }

  // Update user profile
  Future<bool> updateProfile(Map<String, dynamic> profileData) async {
    try {
      // This would typically make an API call to update user profile
      // For now, we'll just update locally
      if (_user != null) {
        _user = _user!.copyWith(
          name: profileData['name'] ?? _user!.name,
          phone: profileData['phone'] ?? _user!.phone,
          avatarUrl: profileData['avatarUrl'] ?? _user!.avatarUrl,
        );
        notifyListeners();
        return true;
      }
      return false;
    } catch (e) {
      _setError(e.toString());
      return false;
    }
  }

  // Clear error
  void clearError() {
    _error = null;
    notifyListeners();
  }

  // Private methods
  void _setState(AuthState newState) {
    _state = newState;
    _error = null;
    notifyListeners();
  }

  void _setError(String errorMessage) {
    _error = errorMessage;
    _state = AuthState.error;
    notifyListeners();
  }
}
