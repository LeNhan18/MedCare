// This is a basic Flutter widget test.
//
// To perform an interaction with a widget in your test, use the WidgetTester
// utility in the flutter_test package. For example, you can send tap and scroll
// gestures. You can also use WidgetTester to find child widgets in the widget
// tree, read text, and verify that the values of widget properties are correct.

import 'package:flutter_test/flutter_test.dart';

import 'package:chatbot_app/main.dart';

void main() {
  testWidgets('Medical Chatbot App loads', (WidgetTester tester) async {
    // Build our app and trigger a frame.
    await tester.pumpWidget(const MedicalChatbotApp());

    // Verify that our app loads with splash screen
    expect(find.text('MedChat'), findsOneWidget);
    expect(find.text('Trợ lý y tế thông minh'), findsOneWidget);
  });
}
