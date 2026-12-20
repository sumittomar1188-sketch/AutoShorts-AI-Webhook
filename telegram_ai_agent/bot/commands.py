from telegram.ext import CommandHandler

from telegram_ai_agent.bot.handlers import (
    cancel_story_command,
    newchat_command,
    start_command,
    story_command,
    story_last_command,
)


def command_handlers() -> list[CommandHandler]:
    return [
        CommandHandler("start", start_command),
        CommandHandler("newchat", newchat_command),
        CommandHandler("story", story_command),
        CommandHandler("storylast", story_last_command),
        CommandHandler("cancelstory", cancel_story_command),
    ]
