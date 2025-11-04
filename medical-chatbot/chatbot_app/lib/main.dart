import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import 'providers/auth_provider.dart';
import 'providers/chat_provider.dart';
import 'screens/login_screen.dart';
import 'screens/chat_screen.dart';
import 'models/user.dart';
import 'utils/theme.dart';

void main() {
  runApp(const MedicalChatbotApp());
}

class MedicalChatbotApp extends StatelessWidget {
  const MedicalChatbotApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MultiProvider(
      providers: [
        ChangeNotifierProvider(create: (_) => AuthProvider()),
        ChangeNotifierProvider(create: (_) => ChatProvider()),
      ],
      child: MaterialApp(
        title: 'Trợ lý Y tế AI',
        theme: AppTheme.lightTheme,
        darkTheme: AppTheme.darkTheme,
        themeMode: ThemeMode.system,
        debugShowCheckedModeBanner: false,
        home: const AuthWrapper(),
        routes: {
          '/login': (context) => const LoginScreen(),
          '/chat':
              (context) => Consumer<AuthProvider>(
                builder: (context, authProvider, _) {
                  if (authProvider.user != null) {
                    final user = User(
                      id: authProvider.user!.id,
                      name: authProvider.user!.name,
                      email: authProvider.user!.email,
                      avatarUrl: authProvider.user!.avatarUrl,
                      createdAt: authProvider.user!.createdAt,
                    );
                    return ChatScreen(user: user);
                  }
                  return const LoginScreen();
                },
              ),
        },
      ),
    );
  }
}

class AuthWrapper extends StatefulWidget {
  const AuthWrapper({super.key});

  @override
  State<AuthWrapper> createState() => _AuthWrapperState();
}

class _AuthWrapperState extends State<AuthWrapper> {
  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addPostFrameCallback((_) {
      Provider.of<AuthProvider>(context, listen: false).initialize();
    });
  }

  @override
  Widget build(BuildContext context) {
    return Consumer<AuthProvider>(
      builder: (context, authProvider, child) {
        switch (authProvider.state) {
          case AuthState.initial:
          case AuthState.loading:
            return const SplashScreen();
          case AuthState.authenticated:
            if (authProvider.user != null) {
              final user = User(
                id: authProvider.user!.id,
                name: authProvider.user!.name,
                email: authProvider.user!.email,
                avatarUrl: authProvider.user!.avatarUrl,
                createdAt: authProvider.user!.createdAt,
              );
              return ChatScreen(user: user);
            }
            return const LoginScreen();
          case AuthState.unauthenticated:
          case AuthState.error:
            return const LoginScreen();
        }
      },
    );
  }
}

class SplashScreen extends StatefulWidget {
  const SplashScreen({super.key});

  @override
  State<SplashScreen> createState() => _SplashScreenState();
}

class _SplashScreenState extends State<SplashScreen> {
  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: AppColors.primary,
      body: Center(
        child: Column(
          mainAxisAlignment: MainAxisAlignment.center,
          children: [
            Icon(
              Icons.medical_services,
              size: 100,
              color: AppColors.textOnDark,
            ),
            const SizedBox(height: 24),
            Text(
              'MedChat',
              style: AppTextStyles.heading1.copyWith(
                color: AppColors.textOnDark,
              ),
            ),
            const SizedBox(height: 8),
            Text(
              'Trợ lý y tế thông minh',
              style: AppTextStyles.body1.copyWith(
                color: AppColors.textOnDark.withOpacity(0.8),
              ),
            ),
            const SizedBox(height: 48),
            const CircularProgressIndicator(
              valueColor: AlwaysStoppedAnimation<Color>(AppColors.textOnDark),
            ),
          ],
        ),
      ),
    );
  }
}
