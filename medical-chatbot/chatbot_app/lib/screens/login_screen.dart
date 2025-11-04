import 'package:flutter/material.dart';
import 'package:provider/provider.dart';
import '../providers/auth_provider.dart';
import '../models/auth_models.dart';
import '../utils/theme.dart';
import '../widgets/custom_button.dart';
import '../widgets/custom_text_field.dart';
import 'register_screen.dart';

class LoginScreen extends StatefulWidget {
  const LoginScreen({super.key});

  @override
  State<LoginScreen> createState() => _LoginScreenState();
}

class _LoginScreenState extends State<LoginScreen> {
  final _formKey = GlobalKey<FormState>();
  final _emailController = TextEditingController();
  final _passwordController = TextEditingController();

  bool _obscurePassword = true;
  bool _rememberMe = false;

  @override
  void dispose() {
    _emailController.dispose();
    _passwordController.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: SafeArea(
        child: Consumer<AuthProvider>(
          builder: (context, authProvider, child) {
            return SingleChildScrollView(
              padding: const EdgeInsets.all(AppSizes.paddingL),
              child: Form(
                key: _formKey,
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: [
                    const SizedBox(height: AppSizes.paddingXL),
                    _buildLogo(),
                    const SizedBox(height: AppSizes.paddingXL),
                    _buildTitle(),
                    const SizedBox(height: AppSizes.paddingL),
                    _buildEmailField(),
                    const SizedBox(height: AppSizes.paddingM),
                    _buildPasswordField(),
                    const SizedBox(height: AppSizes.paddingS),
                    _buildRememberMeRow(),
                    const SizedBox(height: AppSizes.paddingL),
                    _buildLoginButton(authProvider),
                    const SizedBox(height: AppSizes.paddingM),
                    _buildDemoLoginButton(authProvider),
                    const SizedBox(height: AppSizes.paddingM),
                    _buildForgotPasswordButton(),
                    const SizedBox(height: AppSizes.paddingL),
                    _buildDivider(),
                    const SizedBox(height: AppSizes.paddingL),
                    _buildRegisterButton(),
                    if (authProvider.error != null) ...[
                      const SizedBox(height: AppSizes.paddingM),
                      _buildErrorMessage(authProvider.error!),
                    ],
                  ],
                ),
              ),
            );
          },
        ),
      ),
    );
  }

  Widget _buildLogo() {
    return Center(
      child: Container(
        width: 100,
        height: 100,
        decoration: BoxDecoration(
          color: AppColors.primary,
          borderRadius: BorderRadius.circular(50),
          boxShadow: [
            BoxShadow(
              color: AppColors.primary.withOpacity(0.3),
              blurRadius: 20,
              offset: const Offset(0, 10),
            ),
          ],
        ),
        child: const Icon(
          Icons.medical_services,
          size: 50,
          color: AppColors.textOnDark,
        ),
      ),
    );
  }

  Widget _buildTitle() {
    return Column(
      children: [
        Text(
          'Đăng nhập',
          style: AppTextStyles.heading1.copyWith(color: AppColors.primary),
          textAlign: TextAlign.center,
        ),
        const SizedBox(height: AppSizes.paddingS),
        Text(
          'Chào mừng bạn trở lại với Trợ lý Y tế AI',
          style: AppTextStyles.body2,
          textAlign: TextAlign.center,
        ),
      ],
    );
  }

  Widget _buildEmailField() {
    return CustomTextField(
      controller: _emailController,
      label: 'Email',
      hintText: 'Nhập email của bạn',
      keyboardType: TextInputType.emailAddress,
      prefixIcon: Icons.email_outlined,
      validator: (value) {
        if (value == null || value.isEmpty) {
          return 'Vui lòng nhập email';
        }
        if (!RegExp(r'^[\w-\.]+@([\w-]+\.)+[\w-]{2,4}$').hasMatch(value)) {
          return 'Email không hợp lệ';
        }
        return null;
      },
    );
  }

  Widget _buildPasswordField() {
    return CustomTextField(
      controller: _passwordController,
      label: 'Mật khẩu',
      hintText: 'Nhập mật khẩu của bạn',
      obscureText: _obscurePassword,
      prefixIcon: Icons.lock_outlined,
      suffixIcon: IconButton(
        icon: Icon(
          _obscurePassword ? Icons.visibility : Icons.visibility_off,
          color: AppColors.textSecondary,
        ),
        onPressed: () {
          setState(() {
            _obscurePassword = !_obscurePassword;
          });
        },
      ),
      validator: (value) {
        if (value == null || value.isEmpty) {
          return 'Vui lòng nhập mật khẩu';
        }
        if (value.length < 6) {
          return 'Mật khẩu phải có ít nhất 6 ký tự';
        }
        return null;
      },
    );
  }

  Widget _buildRememberMeRow() {
    return Row(
      children: [
        Checkbox(
          value: _rememberMe,
          onChanged: (value) {
            setState(() {
              _rememberMe = value ?? false;
            });
          },
        ),
        const Text('Ghi nhớ đăng nhập'),
        const Spacer(),
        TextButton(
          onPressed: _showForgotPasswordDialog,
          child: const Text('Quên mật khẩu?'),
        ),
      ],
    );
  }

  Widget _buildLoginButton(AuthProvider authProvider) {
    return CustomButton(
      text: 'Đăng nhập',
      onPressed: authProvider.isLoading ? null : _handleLogin,
      isLoading: authProvider.isLoading,
    );
  }

  Widget _buildDemoLoginButton(AuthProvider authProvider) {
    return CustomButton(
      text: 'Đăng nhập Demo',
      onPressed: authProvider.isLoading ? null : _handleDemoLogin,
      variant: ButtonVariant.outlined,
    );
  }

  Widget _buildForgotPasswordButton() {
    return TextButton(
      onPressed: _showForgotPasswordDialog,
      child: const Text('Quên mật khẩu?'),
    );
  }

  Widget _buildDivider() {
    return Row(
      children: [
        const Expanded(child: Divider()),
        Padding(
          padding: const EdgeInsets.symmetric(horizontal: AppSizes.paddingM),
          child: Text(
            'HOẶC',
            style: AppTextStyles.caption.copyWith(
              color: AppColors.textSecondary,
            ),
          ),
        ),
        const Expanded(child: Divider()),
      ],
    );
  }

  Widget _buildRegisterButton() {
    return CustomButton(
      text: 'Tạo tài khoản mới',
      onPressed: () => _navigateToRegister(),
      variant: ButtonVariant.text,
    );
  }

  Widget _buildErrorMessage(String error) {
    return Container(
      padding: const EdgeInsets.all(AppSizes.paddingM),
      decoration: BoxDecoration(
        color: AppColors.error.withOpacity(0.1),
        borderRadius: BorderRadius.circular(AppSizes.radiusM),
        border: Border.all(color: AppColors.error.withOpacity(0.3)),
      ),
      child: Row(
        children: [
          const Icon(
            Icons.error_outline,
            color: AppColors.error,
            size: AppSizes.iconM,
          ),
          const SizedBox(width: AppSizes.paddingS),
          Expanded(
            child: Text(
              error,
              style: AppTextStyles.body2.copyWith(color: AppColors.error),
            ),
          ),
          IconButton(
            icon: const Icon(
              Icons.close,
              color: AppColors.error,
              size: AppSizes.iconS,
            ),
            onPressed: () {
              Provider.of<AuthProvider>(context, listen: false).clearError();
            },
          ),
        ],
      ),
    );
  }

  Future<void> _handleLogin() async {
    if (!_formKey.currentState!.validate()) return;

    final authProvider = Provider.of<AuthProvider>(context, listen: false);

    final loginRequest = LoginRequest(
      email: _emailController.text.trim(),
      password: _passwordController.text,
      rememberMe: _rememberMe,
    );

    final success = await authProvider.login(loginRequest);

    if (success && mounted) {
      Navigator.of(context).pushReplacementNamed('/chat');
    }
  }

  Future<void> _handleDemoLogin() async {
    final authProvider = Provider.of<AuthProvider>(context, listen: false);

    final loginRequest = LoginRequest(
      email: 'demo@medchat.app',
      password: 'demo123',
      rememberMe: false,
    );

    final success = await authProvider.login(loginRequest);

    if (success && mounted) {
      Navigator.of(context).pushReplacementNamed('/chat');
    }
  }

  void _navigateToRegister() {
    Navigator.of(
      context,
    ).push(MaterialPageRoute(builder: (context) => const RegisterScreen()));
  }

  void _showForgotPasswordDialog() {
    final emailController = TextEditingController();

    showDialog(
      context: context,
      builder:
          (context) => AlertDialog(
            title: const Text('Quên mật khẩu'),
            content: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                const Text('Nhập email để nhận hướng dẫn đặt lại mật khẩu:'),
                const SizedBox(height: AppSizes.paddingM),
                TextField(
                  controller: emailController,
                  decoration: const InputDecoration(
                    labelText: 'Email',
                    border: OutlineInputBorder(),
                  ),
                  keyboardType: TextInputType.emailAddress,
                ),
              ],
            ),
            actions: [
              TextButton(
                onPressed: () => Navigator.of(context).pop(),
                child: const Text('Hủy'),
              ),
              ElevatedButton(
                onPressed: () async {
                  final email = emailController.text.trim();
                  if (email.isNotEmpty) {
                    final authProvider = Provider.of<AuthProvider>(
                      context,
                      listen: false,
                    );
                    final success = await authProvider.resetPassword(email);

                    Navigator.of(context).pop();

                    if (success && mounted) {
                      ScaffoldMessenger.of(context).showSnackBar(
                        const SnackBar(
                          content: Text(
                            'Đã gửi hướng dẫn đặt lại mật khẩu qua email',
                          ),
                          backgroundColor: AppColors.success,
                        ),
                      );
                    }
                  }
                },
                child: const Text('Gửi'),
              ),
            ],
          ),
    );
  }
}
