import 'package:flutter/material.dart';
import '../models/message.dart';
import '../utils/theme.dart';
import '../utils/app_utils.dart';

class MessageBubble extends StatelessWidget {
  final Message message;
  final VoidCallback? onTap;
  final Function(QuickReply)? onQuickReplyPressed;

  const MessageBubble({
    super.key,
    required this.message,
    this.onTap,
    this.onQuickReplyPressed,
  });

  @override
  Widget build(BuildContext context) {
    final isUser = message.sender == MessageSender.user;
    final isEmergency =
        message.intent != null &&
        AppUtils.isEmergencyIntent(message.intent!.name);

    return Container(
      margin: const EdgeInsets.symmetric(
        horizontal: AppSizes.paddingM,
        vertical: AppSizes.paddingXS,
      ),
      child: Column(
        crossAxisAlignment:
            isUser ? CrossAxisAlignment.end : CrossAxisAlignment.start,
        children: [
          Row(
            mainAxisAlignment:
                isUser ? MainAxisAlignment.end : MainAxisAlignment.start,
            crossAxisAlignment: CrossAxisAlignment.end,
            children: [
              if (!isUser) _buildAvatar(),
              if (!isUser) const SizedBox(width: AppSizes.paddingS),
              Flexible(
                child: GestureDetector(
                  onTap: onTap,
                  child: Container(
                    constraints: const BoxConstraints(
                      maxWidth: AppSizes.maxMessageWidth,
                    ),
                    padding: const EdgeInsets.all(AppSizes.paddingM),
                    decoration: BoxDecoration(
                      color: _getBubbleColor(isUser, isEmergency),
                      borderRadius: _getBorderRadius(isUser),
                      boxShadow: [
                        BoxShadow(
                          color: Colors.black.withOpacity(0.1),
                          blurRadius: 4,
                          offset: const Offset(0, 2),
                        ),
                      ],
                    ),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        _buildMessageContent(isUser),
                        if (message.confidence != null && !isUser)
                          _buildConfidenceIndicator(),
                        if (message.intent != null && !isUser)
                          _buildIntentIndicator(),
                      ],
                    ),
                  ),
                ),
              ),
              if (isUser) const SizedBox(width: AppSizes.paddingS),
              if (isUser) _buildAvatar(),
            ],
          ),
          const SizedBox(height: AppSizes.paddingXS),
          Padding(
            padding: EdgeInsets.only(
              left: isUser ? 0 : AppSizes.avatarS + AppSizes.paddingS,
              right: isUser ? AppSizes.avatarS + AppSizes.paddingS : 0,
            ),
            child: Text(
              AppUtils.formatTimestamp(message.timestamp),
              style: AppTextStyles.timestamp,
            ),
          ),
          if (message.quickReplies != null && message.quickReplies!.isNotEmpty)
            _buildQuickReplies(),
        ],
      ),
    );
  }

  Widget _buildAvatar() {
    final isUser = message.sender == MessageSender.user;

    return CircleAvatar(
      radius: AppSizes.avatarS / 2,
      backgroundColor: isUser ? AppColors.primary : AppColors.secondary,
      child: Icon(
        isUser ? Icons.person : Icons.medical_services,
        size: AppSizes.iconM,
        color: AppColors.textOnDark,
      ),
    );
  }

  Color _getBubbleColor(bool isUser, bool isEmergency) {
    if (isEmergency) return AppColors.emergency;
    if (isUser) return AppColors.userMessage;
    return AppColors.botMessage;
  }

  BorderRadius _getBorderRadius(bool isUser) {
    return BorderRadius.only(
      topLeft: const Radius.circular(AppSizes.radiusL),
      topRight: const Radius.circular(AppSizes.radiusL),
      bottomLeft:
          isUser
              ? const Radius.circular(AppSizes.radiusL)
              : const Radius.circular(AppSizes.radiusS),
      bottomRight:
          isUser
              ? const Radius.circular(AppSizes.radiusS)
              : const Radius.circular(AppSizes.radiusL),
    );
  }

  Widget _buildMessageContent(bool isUser) {
    return Text(
      message.content,
      style: isUser ? AppTextStyles.messageUser : AppTextStyles.messageBot,
    );
  }

  Widget _buildConfidenceIndicator() {
    return Container(
      margin: const EdgeInsets.only(top: AppSizes.paddingS),
      padding: const EdgeInsets.symmetric(
        horizontal: AppSizes.paddingS,
        vertical: AppSizes.paddingXS,
      ),
      decoration: BoxDecoration(
        color: Colors.black.withOpacity(0.1),
        borderRadius: BorderRadius.circular(AppSizes.radiusS),
      ),
      child: Text(
        'Độ tin cậy: ${AppUtils.formatConfidence(message.confidence!)}',
        style: AppTextStyles.caption,
      ),
    );
  }

  Widget _buildIntentIndicator() {
    return Container(
      margin: const EdgeInsets.only(top: AppSizes.paddingXS),
      child: Row(
        children: [
          Icon(
            _getIntentIcon(message.intent!),
            size: AppSizes.iconS,
            color: AppColors.textSecondary,
          ),
          const SizedBox(width: AppSizes.paddingXS),
          Text(
            AppUtils.getIntentDisplayName(message.intent!.name),
            style: AppTextStyles.caption,
          ),
        ],
      ),
    );
  }

  IconData _getIntentIcon(IntentType intent) {
    switch (intent) {
      case IntentType.symptom_inquiry:
        return Icons.health_and_safety;
      case IntentType.drug_question:
        return Icons.medication;
      case IntentType.emergency:
        return Icons.emergency;
      case IntentType.dosage_question:
        return Icons.medication_liquid;
      case IntentType.side_effects:
        return Icons.warning;
      case IntentType.general_health:
        return Icons.favorite;
      case IntentType.greeting:
        return Icons.waving_hand;
      default:
        return Icons.help_outline;
    }
  }

  Widget _buildQuickReplies() {
    return Container(
      margin: const EdgeInsets.only(top: AppSizes.paddingS),
      child: Wrap(
        spacing: AppSizes.paddingS,
        runSpacing: AppSizes.paddingXS,
        children:
            message.quickReplies!.map((quickReply) {
              return GestureDetector(
                onTap: () => onQuickReplyPressed?.call(quickReply),
                child: Container(
                  padding: const EdgeInsets.symmetric(
                    horizontal: AppSizes.paddingM,
                    vertical: AppSizes.paddingS,
                  ),
                  decoration: BoxDecoration(
                    border: Border.all(color: AppColors.primary),
                    borderRadius: BorderRadius.circular(AppSizes.radiusL),
                  ),
                  child: Text(
                    quickReply.title,
                    style: const TextStyle(
                      color: AppColors.primary,
                      fontWeight: FontWeight.w500,
                    ),
                  ),
                ),
              );
            }).toList(),
      ),
    );
  }
}
