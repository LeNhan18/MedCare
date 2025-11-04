import 'dart:convert';
import 'package:http/http.dart' as http;
import 'package:shared_preferences/shared_preferences.dart';
import '../models/auth_models.dart';

class AuthService {
  static const String _baseUrl = 'http://localhost:8000/api/auth';
  static const String _tokenKey = 'auth_token';
  static const String _refreshTokenKey = 'refresh_token';
  static const String _userKey = 'user_data';

  static const Map<String, String> _headers = {
    'Content-Type': 'application/json',
    'Accept': 'application/json',
  };

  // Login user
  Future<AuthResponse> login(LoginRequest request) async {
    try {
      final response = await http.post(
        Uri.parse('$_baseUrl/login'),
        headers: _headers,
        body: jsonEncode(request.toJson()),
      );

      if (response.statusCode == 200) {
        final data = jsonDecode(response.body);
        final authResponse = AuthResponse.fromJson(data);

        // Save auth data locally
        await _saveAuthData(authResponse);

        return authResponse;
      } else {
        final error = jsonDecode(response.body);
        throw Exception(error['message'] ?? 'Đăng nhập thất bại');
      }
    } catch (e) {
      // Fallback for demo - create mock user
      if (request.email == 'demo@medchat.app' &&
          request.password == 'demo123') {
        return _createDemoAuthResponse();
      }

      throw Exception('Lỗi kết nối: ${e.toString()}');
    }
  }

  // Register user
  Future<AuthResponse> register(RegisterRequest request) async {
    try {
      // Validate passwords match
      if (request.password != request.confirmPassword) {
        throw Exception('Mật khẩu xác nhận không khớp');
      }

      // Validate email format
      if (!_isValidEmail(request.email)) {
        throw Exception('Email không hợp lệ');
      }

      // Validate password strength
      if (!_isValidPassword(request.password)) {
        throw Exception('Mật khẩu phải có ít nhất 6 ký tự');
      }

      final response = await http.post(
        Uri.parse('$_baseUrl/register'),
        headers: _headers,
        body: jsonEncode(request.toJson()),
      );

      if (response.statusCode == 201) {
        final data = jsonDecode(response.body);
        final authResponse = AuthResponse.fromJson(data);

        // Save auth data locally
        await _saveAuthData(authResponse);

        return authResponse;
      } else {
        final error = jsonDecode(response.body);
        throw Exception(error['message'] ?? 'Đăng ký thất bại');
      }
    } catch (e) {
      // For demo purposes - create mock registration
      if (_isValidEmail(request.email) && _isValidPassword(request.password)) {
        return _createDemoRegistrationResponse(request);
      }

      throw Exception(e.toString());
    }
  }

  // Logout
  Future<void> logout() async {
    try {
      final token = await getToken();
      if (token != null) {
        await http.post(
          Uri.parse('$_baseUrl/logout'),
          headers: {..._headers, 'Authorization': 'Bearer $token'},
        );
      }
    } catch (e) {
      // Continue with local logout even if server request fails
      print('Logout error: $e');
    } finally {
      await _clearAuthData();
    }
  }

  // Get current user
  Future<AuthUser?> getCurrentUser() async {
    try {
      final prefs = await SharedPreferences.getInstance();
      final userData = prefs.getString(_userKey);

      if (userData != null) {
        final userJson = jsonDecode(userData);
        return AuthUser.fromJson(userJson);
      }
    } catch (e) {
      print('Error getting current user: $e');
    }
    return null;
  }

  // Check if user is logged in
  Future<bool> isLoggedIn() async {
    try {
      final token = await getToken();
      if (token == null) return false;

      // Check if token is still valid
      final response = await http.get(
        Uri.parse('$_baseUrl/verify'),
        headers: {..._headers, 'Authorization': 'Bearer $token'},
      );

      return response.statusCode == 200;
    } catch (e) {
      // For demo, check if we have user data
      final user = await getCurrentUser();
      return user != null;
    }
  }

  // Get stored token
  Future<String?> getToken() async {
    try {
      final prefs = await SharedPreferences.getInstance();
      return prefs.getString(_tokenKey);
    } catch (e) {
      return null;
    }
  }

  // Refresh token
  Future<AuthResponse?> refreshToken() async {
    try {
      final prefs = await SharedPreferences.getInstance();
      final refreshToken = prefs.getString(_refreshTokenKey);

      if (refreshToken == null) return null;

      final response = await http.post(
        Uri.parse('$_baseUrl/refresh'),
        headers: _headers,
        body: jsonEncode({'refreshToken': refreshToken}),
      );

      if (response.statusCode == 200) {
        final data = jsonDecode(response.body);
        final authResponse = AuthResponse.fromJson(data);

        await _saveAuthData(authResponse);
        return authResponse;
      }
    } catch (e) {
      print('Refresh token error: $e');
    }

    return null;
  }

  // Change password
  Future<void> changePassword(
    String currentPassword,
    String newPassword,
  ) async {
    final token = await getToken();
    if (token == null) throw Exception('Không tìm thấy token xác thực');

    try {
      final response = await http.post(
        Uri.parse('$_baseUrl/change-password'),
        headers: {..._headers, 'Authorization': 'Bearer $token'},
        body: jsonEncode({
          'currentPassword': currentPassword,
          'newPassword': newPassword,
        }),
      );

      if (response.statusCode != 200) {
        final error = jsonDecode(response.body);
        throw Exception(error['message'] ?? 'Đổi mật khẩu thất bại');
      }
    } catch (e) {
      throw Exception('Lỗi đổi mật khẩu: ${e.toString()}');
    }
  }

  // Reset password
  Future<void> resetPassword(String email) async {
    try {
      final response = await http.post(
        Uri.parse('$_baseUrl/reset-password'),
        headers: _headers,
        body: jsonEncode({'email': email}),
      );

      if (response.statusCode != 200) {
        final error = jsonDecode(response.body);
        throw Exception(
          error['message'] ?? 'Gửi yêu cầu đặt lại mật khẩu thất bại',
        );
      }
    } catch (e) {
      throw Exception('Lỗi đặt lại mật khẩu: ${e.toString()}');
    }
  }

  // Private methods
  Future<void> _saveAuthData(AuthResponse authResponse) async {
    final prefs = await SharedPreferences.getInstance();

    await prefs.setString(_tokenKey, authResponse.token);
    await prefs.setString(_refreshTokenKey, authResponse.refreshToken);
    await prefs.setString(_userKey, jsonEncode(authResponse.user.toJson()));
  }

  Future<void> _clearAuthData() async {
    final prefs = await SharedPreferences.getInstance();

    await prefs.remove(_tokenKey);
    await prefs.remove(_refreshTokenKey);
    await prefs.remove(_userKey);
  }

  AuthResponse _createDemoAuthResponse() {
    final user = AuthUser(
      id: 'demo-user-id',
      email: 'demo@medchat.app',
      name: 'Người dùng Demo',
      createdAt: DateTime.now(),
      lastLoginAt: DateTime.now(),
      isEmailVerified: true,
    );

    return AuthResponse(
      user: user,
      token: 'demo-token-12345',
      refreshToken: 'demo-refresh-token-12345',
      expiresAt: DateTime.now().add(const Duration(days: 7)),
    );
  }

  AuthResponse _createDemoRegistrationResponse(RegisterRequest request) {
    final user = AuthUser(
      id: 'new-user-${DateTime.now().millisecondsSinceEpoch}',
      email: request.email,
      name: request.name,
      phone: request.phone,
      createdAt: DateTime.now(),
      isEmailVerified: false,
    );

    return AuthResponse(
      user: user,
      token: 'new-token-${DateTime.now().millisecondsSinceEpoch}',
      refreshToken:
          'new-refresh-token-${DateTime.now().millisecondsSinceEpoch}',
      expiresAt: DateTime.now().add(const Duration(days: 7)),
    );
  }

  bool _isValidEmail(String email) {
    return RegExp(r'^[\w-\.]+@([\w-]+\.)+[\w-]{2,4}$').hasMatch(email);
  }

  bool _isValidPassword(String password) {
    return password.length >= 6;
  }
}
