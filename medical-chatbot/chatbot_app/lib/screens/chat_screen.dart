import 'package:flutter/material.dart';
import 'package:provider/provider.dart';
import '../providers/chat_provider.dart';
import '../services/voice_service.dart';
import '../models/user.dart';
import '../widgets/message_bubble.dart';
import '../utils/theme.dart';
import '../utils/app_utils.dart';

class ChatScreen extends StatefulWidget {
  final User user;

  const ChatScreen({super.key, required this.user});

  @override
  State<ChatScreen> createState() => _ChatScreenState();
}

class _ChatScreenState extends State<ChatScreen> with TickerProviderStateMixin {
  final TextEditingController _messageController = TextEditingController();
  final ScrollController _scrollController = ScrollController();
  final VoiceService _voiceService = VoiceService();

  late AnimationController _typingAnimationController;
  bool _isVoiceEnabled = false;
  bool _isListening = false;

  @override
  void initState() {
    super.initState();
    _initializeChat();
    _initializeVoice();
    _initializeAnimations();
  }

  @override
  void dispose() {
    _messageController.dispose();
    _scrollController.dispose();
    _voiceService.dispose();
    _typingAnimationController.dispose();
    super.dispose();
  }

  Future<void> _initializeChat() async {
    final chatProvider = Provider.of<ChatProvider>(context, listen: false);
    await chatProvider.initialize(widget.user.id);

    if (chatProvider.currentSession == null) {
      await chatProvider.createNewSession(widget.user.id);
    }

    _scrollToBottom();
  }

  Future<void> _initializeVoice() async {
    await _voiceService.initialize();
    setState(() {
      _isVoiceEnabled = _voiceService.isAvailable;
    });
  }

  void _initializeAnimations() {
    _typingAnimationController = AnimationController(
      duration: const Duration(seconds: 1),
      vsync: this,
    )..repeat();
  }

  void _scrollToBottom() {
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (_scrollController.hasClients) {
        _scrollController.animateTo(
          _scrollController.position.maxScrollExtent,
          duration: const Duration(milliseconds: 300),
          curve: Curves.easeOut,
        );
      }
    });
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: _buildAppBar(),
      body: Column(
        children: [
          Expanded(child: _buildMessageList()),
          _buildTypingIndicator(),
          _buildMessageInput(),
        ],
      ),
      drawer: _buildDrawer(),
    );
  }

  PreferredSizeWidget _buildAppBar() {
    return AppBar(
      title: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          const Text(
            'Trợ lý Y tế AI',
            style: TextStyle(fontSize: 18, fontWeight: FontWeight.bold),
          ),
          Consumer<ChatProvider>(
            builder: (context, chatProvider, child) {
              if (chatProvider.isLoading) {
                return const Text(
                  'Đang kết nối...',
                  style: TextStyle(fontSize: 12),
                );
              }
              return Text(
                chatProvider.currentSession?.title ?? 'Cuộc trò chuyện mới',
                style: const TextStyle(fontSize: 12),
              );
            },
          ),
        ],
      ),
      actions: [
        IconButton(
          icon: const Icon(Icons.refresh),
          onPressed: () => _refreshChat(),
        ),
        IconButton(
          icon: const Icon(Icons.more_vert),
          onPressed: () => _showMoreOptions(),
        ),
      ],
    );
  }

  Widget _buildMessageList() {
    return Consumer<ChatProvider>(
      builder: (context, chatProvider, child) {
        if (chatProvider.isLoading && chatProvider.messages.isEmpty) {
          return const Center(child: CircularProgressIndicator());
        }

        if (chatProvider.messages.isEmpty) {
          return _buildEmptyState();
        }

        return ListView.builder(
          controller: _scrollController,
          itemCount: chatProvider.messages.length,
          itemBuilder: (context, index) {
            final message = chatProvider.messages[index];
            return MessageBubble(
              message: message,
              onQuickReplyPressed: (quickReply) {
                chatProvider.sendQuickReply(quickReply);
                _scrollToBottom();
              },
            );
          },
        );
      },
    );
  }

  Widget _buildEmptyState() {
    return Center(
      child: Padding(
        padding: const EdgeInsets.all(AppSizes.paddingXL),
        child: Column(
          mainAxisAlignment: MainAxisAlignment.center,
          children: [
            const Icon(
              Icons.medical_services,
              size: 64,
              color: AppColors.primary,
            ),
            const SizedBox(height: AppSizes.paddingL),
            Text(
              AppUtils.getGreetingByTime(),
              style: AppTextStyles.heading2,
              textAlign: TextAlign.center,
            ),
            const SizedBox(height: AppSizes.paddingM),
            const Text(
              'Tôi là trợ lý y tế AI của bạn. Tôi có thể giúp bạn:\n\n'
              '• Tư vấn về triệu chứng\n'
              '• Thông tin về thuốc\n'
              '• Câu hỏi sức khỏe tổng quát\n'
              '• Hướng dẫn sơ cứu',
              style: AppTextStyles.body1,
              textAlign: TextAlign.center,
            ),
            const SizedBox(height: AppSizes.paddingXL),
            Wrap(
              spacing: AppSizes.paddingS,
              runSpacing: AppSizes.paddingS,
              alignment: WrapAlignment.center,
              children:
                  AppUtils.getQuickReplySuggestions('general').map((
                    suggestion,
                  ) {
                    return _buildSuggestionChip(suggestion);
                  }).toList(),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildSuggestionChip(String suggestion) {
    return ActionChip(
      label: Text(suggestion),
      onPressed: () => _sendMessage(suggestion),
      backgroundColor: AppColors.primary.withOpacity(0.1),
      labelStyle: const TextStyle(color: AppColors.primary),
    );
  }

  Widget _buildTypingIndicator() {
    return Consumer<ChatProvider>(
      builder: (context, chatProvider, child) {
        if (!chatProvider.isTyping) return const SizedBox.shrink();

        return Container(
          padding: const EdgeInsets.all(AppSizes.paddingM),
          child: Row(
            children: [
              const CircleAvatar(
                radius: AppSizes.avatarS / 2,
                backgroundColor: AppColors.secondary,
                child: Icon(
                  Icons.medical_services,
                  size: AppSizes.iconM,
                  color: AppColors.textOnDark,
                ),
              ),
              const SizedBox(width: AppSizes.paddingM),
              AnimatedBuilder(
                animation: _typingAnimationController,
                builder: (context, child) {
                  return Row(
                    children: List.generate(3, (index) {
                      return Container(
                        margin: const EdgeInsets.symmetric(horizontal: 2),
                        width: 8,
                        height: 8,
                        decoration: BoxDecoration(
                          color: AppColors.textSecondary.withOpacity(
                            0.3 +
                                0.7 *
                                    (((_typingAnimationController.value +
                                            index * 0.3) %
                                        1.0)),
                          ),
                          shape: BoxShape.circle,
                        ),
                      );
                    }),
                  );
                },
              ),
              const SizedBox(width: AppSizes.paddingS),
              const Text('Đang trả lời...', style: AppTextStyles.body2),
            ],
          ),
        );
      },
    );
  }

  Widget _buildMessageInput() {
    return Container(
      padding: const EdgeInsets.all(AppSizes.paddingM),
      decoration: BoxDecoration(
        color: Theme.of(context).scaffoldBackgroundColor,
        border: Border(
          top: BorderSide(color: Colors.grey.withOpacity(0.3), width: 1),
        ),
      ),
      child: Row(
        children: [
          Expanded(
            child: TextField(
              controller: _messageController,
              decoration: InputDecoration(
                hintText: 'Nhập câu hỏi của bạn...',
                border: OutlineInputBorder(
                  borderRadius: BorderRadius.circular(AppSizes.radiusL),
                ),
                contentPadding: const EdgeInsets.symmetric(
                  horizontal: AppSizes.paddingM,
                  vertical: AppSizes.paddingS,
                ),
              ),
              textInputAction: TextInputAction.send,
              onSubmitted: _sendMessage,
              maxLines: null,
            ),
          ),
          const SizedBox(width: AppSizes.paddingS),
          if (_isVoiceEnabled) _buildVoiceButton(),
          _buildSendButton(),
        ],
      ),
    );
  }

  Widget _buildVoiceButton() {
    return Container(
      margin: const EdgeInsets.only(right: AppSizes.paddingS),
      child: FloatingActionButton(
        mini: true,
        onPressed: _toggleVoiceRecording,
        backgroundColor:
            _isListening ? AppColors.emergency : AppColors.secondary,
        child: Icon(
          _isListening ? Icons.stop : Icons.mic,
          color: AppColors.textOnDark,
        ),
      ),
    );
  }

  Widget _buildSendButton() {
    return FloatingActionButton(
      mini: true,
      onPressed: () => _sendMessage(_messageController.text),
      backgroundColor: AppColors.primary,
      child: const Icon(Icons.send, color: AppColors.textOnDark),
    );
  }

  Widget _buildDrawer() {
    return Drawer(
      child: Consumer<ChatProvider>(
        builder: (context, chatProvider, child) {
          return Column(
            children: [
              _buildDrawerHeader(),
              _buildNewChatButton(chatProvider),
              Expanded(child: _buildChatSessionsList(chatProvider)),
              _buildDrawerFooter(),
            ],
          );
        },
      ),
    );
  }

  Widget _buildDrawerHeader() {
    return DrawerHeader(
      decoration: const BoxDecoration(color: AppColors.primary),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          CircleAvatar(
            radius: 30,
            backgroundImage:
                widget.user.avatarUrl != null
                    ? NetworkImage(widget.user.avatarUrl!)
                    : null,
            child:
                widget.user.avatarUrl == null
                    ? Text(
                      widget.user.name[0].toUpperCase(),
                      style: const TextStyle(
                        fontSize: 24,
                        color: AppColors.textOnDark,
                      ),
                    )
                    : null,
          ),
          const SizedBox(height: AppSizes.paddingM),
          Text(
            widget.user.name,
            style: const TextStyle(
              color: AppColors.textOnDark,
              fontSize: 18,
              fontWeight: FontWeight.bold,
            ),
          ),
          Text(
            widget.user.email,
            style: const TextStyle(color: AppColors.textOnDark, fontSize: 14),
          ),
        ],
      ),
    );
  }

  Widget _buildNewChatButton(ChatProvider chatProvider) {
    return ListTile(
      leading: const Icon(Icons.add_comment),
      title: const Text('Cuộc trò chuyện mới'),
      onTap: () async {
        Navigator.of(context).pop();
        await chatProvider.createNewSession(widget.user.id);
        _scrollToBottom();
      },
    );
  }

  Widget _buildChatSessionsList(ChatProvider chatProvider) {
    if (chatProvider.sessions.isEmpty) {
      return const Center(
        child: Text('Chưa có cuộc trò chuyện nào', style: AppTextStyles.body2),
      );
    }

    return ListView.builder(
      itemCount: chatProvider.sessions.length,
      itemBuilder: (context, index) {
        final session = chatProvider.sessions[index];
        final isCurrentSession = session.id == chatProvider.currentSession?.id;

        return ListTile(
          leading: Icon(
            Icons.chat_bubble_outline,
            color:
                isCurrentSession ? AppColors.primary : AppColors.textSecondary,
          ),
          title: Text(
            session.title,
            style: TextStyle(
              fontWeight:
                  isCurrentSession ? FontWeight.bold : FontWeight.normal,
              color:
                  isCurrentSession ? AppColors.primary : AppColors.textPrimary,
            ),
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
          ),
          subtitle: Text(
            AppUtils.formatRelativeTime(session.updatedAt),
            style: AppTextStyles.caption,
          ),
          selected: isCurrentSession,
          onTap: () async {
            Navigator.of(context).pop();
            if (!isCurrentSession) {
              await chatProvider.loadSession(session.id);
              _scrollToBottom();
            }
          },
          trailing: PopupMenuButton(
            itemBuilder:
                (context) => [
                  PopupMenuItem(
                    value: 'delete',
                    child: const Row(
                      children: [
                        Icon(Icons.delete, color: AppColors.error),
                        SizedBox(width: AppSizes.paddingS),
                        Text('Xóa'),
                      ],
                    ),
                  ),
                ],
            onSelected: (value) {
              if (value == 'delete') {
                _showDeleteSessionDialog(chatProvider, session.id);
              }
            },
          ),
        );
      },
    );
  }

  Widget _buildDrawerFooter() {
    return Container(
      padding: const EdgeInsets.all(AppSizes.paddingM),
      child: Column(
        children: [
          ListTile(
            leading: const Icon(Icons.settings),
            title: const Text('Cài đặt'),
            onTap: () => _showSettings(),
          ),
          ListTile(
            leading: const Icon(Icons.info),
            title: const Text('Về ứng dụng'),
            onTap: () => _showAbout(),
          ),
        ],
      ),
    );
  }

  void _sendMessage(String text) {
    if (text.trim().isEmpty) return;

    final chatProvider = Provider.of<ChatProvider>(context, listen: false);
    chatProvider.sendMessage(AppUtils.sanitizeInput(text));

    _messageController.clear();
    _scrollToBottom();
  }

  void _toggleVoiceRecording() async {
    if (_isListening) {
      await _voiceService.stopListening();
      setState(() {
        _isListening = false;
      });
    } else {
      await _voiceService.startListening(
        onResult: (recognizedWords) {
          setState(() {
            _messageController.text = recognizedWords;
          });
        },
      );
      setState(() {
        _isListening = true;
      });
    }
  }

  void _refreshChat() {
    final chatProvider = Provider.of<ChatProvider>(context, listen: false);
    chatProvider.refreshSessions(widget.user.id);
  }

  void _showMoreOptions() {
    showModalBottomSheet(
      context: context,
      builder:
          (context) => Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              ListTile(
                leading: const Icon(Icons.emergency),
                title: const Text('Thông tin cấp cứu'),
                onTap: () {
                  Navigator.pop(context);
                  _showEmergencyInfo();
                },
              ),
              ListTile(
                leading: const Icon(Icons.medical_information),
                title: const Text('Hướng dẫn sử dụng'),
                onTap: () {
                  Navigator.pop(context);
                  _showUsageGuide();
                },
              ),
              ListTile(
                leading: const Icon(Icons.feedback),
                title: const Text('Phản hồi'),
                onTap: () {
                  Navigator.pop(context);
                  _showFeedbackDialog();
                },
              ),
            ],
          ),
    );
  }

  void _showDeleteSessionDialog(ChatProvider chatProvider, String sessionId) {
    showDialog(
      context: context,
      builder:
          (context) => AlertDialog(
            title: const Text('Xác nhận xóa'),
            content: const Text(
              'Bạn có chắc chắn muốn xóa cuộc trò chuyện này?',
            ),
            actions: [
              TextButton(
                onPressed: () => Navigator.of(context).pop(),
                child: const Text('Hủy'),
              ),
              TextButton(
                onPressed: () {
                  Navigator.of(context).pop();
                  chatProvider.deleteSession(sessionId);
                },
                child: const Text(
                  'Xóa',
                  style: TextStyle(color: AppColors.error),
                ),
              ),
            ],
          ),
    );
  }

  void _showSettings() {
    Navigator.of(context).pop();
    // Navigate to settings screen
  }

  void _showAbout() {
    showDialog(
      context: context,
      builder:
          (context) => AlertDialog(
            title: const Text('Về ứng dụng'),
            content: const Text(
              'Trợ lý Y tế AI v1.0\n\n'
              'Ứng dụng hỗ trợ tư vấn y tế sử dụng trí tuệ nhân tạo.\n\n'
              '⚠️ Lưu ý: Ứng dụng chỉ mang tính chất tham khảo, không thể thay thế chăm sóc y tế chuyên nghiệp.',
            ),
            actions: [
              TextButton(
                onPressed: () => Navigator.of(context).pop(),
                child: const Text('Đóng'),
              ),
            ],
          ),
    );
  }

  void _showEmergencyInfo() {
    showDialog(
      context: context,
      builder:
          (context) => AlertDialog(
            title: const Row(
              children: [
                Icon(Icons.emergency, color: AppColors.emergency),
                SizedBox(width: AppSizes.paddingS),
                Text('Thông tin cấp cứu'),
              ],
            ),
            content: Text(AppUtils.getEmergencyMessage()),
            actions: [
              TextButton(
                onPressed: () => Navigator.of(context).pop(),
                child: const Text('Đóng'),
              ),
            ],
          ),
    );
  }

  void _showUsageGuide() {
    showDialog(
      context: context,
      builder:
          (context) => AlertDialog(
            title: const Text('Hướng dẫn sử dụng'),
            content: const Text(
              '1. Nhập câu hỏi về sức khỏe\n'
              '2. Sử dụng micro để ghi âm\n'
              '3. Nhấn vào gợi ý nhanh\n'
              '4. Xem lịch sử trò chuyện trong menu\n\n'
              'Lưu ý: Luôn tham khảo ý kiến bác sĩ cho các vấn đề nghiêm trọng.',
            ),
            actions: [
              TextButton(
                onPressed: () => Navigator.of(context).pop(),
                child: const Text('Đóng'),
              ),
            ],
          ),
    );
  }

  void _showFeedbackDialog() {
    final TextEditingController feedbackController = TextEditingController();

    showDialog(
      context: context,
      builder:
          (context) => AlertDialog(
            title: const Text('Gửi phản hồi'),
            content: TextField(
              controller: feedbackController,
              maxLines: 4,
              decoration: const InputDecoration(
                hintText: 'Nhập phản hồi của bạn...',
                border: OutlineInputBorder(),
              ),
            ),
            actions: [
              TextButton(
                onPressed: () => Navigator.of(context).pop(),
                child: const Text('Hủy'),
              ),
              TextButton(
                onPressed: () {
                  // Handle feedback submission
                  Navigator.of(context).pop();
                  ScaffoldMessenger.of(context).showSnackBar(
                    const SnackBar(content: Text('Cảm ơn phản hồi của bạn!')),
                  );
                },
                child: const Text('Gửi'),
              ),
            ],
          ),
    );
  }
}
