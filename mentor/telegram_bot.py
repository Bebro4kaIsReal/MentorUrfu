"""Run with python -m mentor.telegram_bot. No public HTTP endpoint required."""
import asyncio
import logging

from telegram import BotCommand, LinkPreviewOptions, Update
from telegram.constants import ChatAction
from telegram.error import Conflict, InvalidToken, NetworkError, TelegramError
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

from .service import BotSettings, ConfigurationError, MentorService
from .intents import service_message

logger = logging.getLogger(__name__)
HELP = (
    "Я помогаю разобраться с организацией проекта по материалам Scrum Guide, Agile Manifesto и Pro Git.\n\n"
    "Отправьте текстовый вопрос, например: «За что отвечает Scrum Master?»\n"
    "В ответе будут ссылки на источники. Если сведений недостаточно, сообщу об этом.\n\n"
    "/sources — список материалов\n/help — помощь\n/privacy — обработка данных\n\n"
    "Каждый вопрос обрабатывается отдельно: память диалога появится на следующем этапе."
)
PRIVACY = (
    "Сообщения проходят через Telegram. При подключённой LLM вопрос и найденные фрагменты "
    "передаются провайдеру API. Не отправляйте персональные сведения и секреты.\n\n"
    "Эта версия бота не сохраняет вопросы и ответы локально и не использует историю переписки. "
    "Политики хранения Telegram и провайдера LLM действуют отдельно."
)


def split_messages(text: str, limit: int = 3500) -> list[str]:
    """Keep each message below Telegram's limit even for emoji (UTF-16 units)."""
    if limit < 2:
        raise ValueError("limit must be at least 2")
    result, start = [], 0
    while start < len(text):
        end, units = start, 0
        while end < len(text):
            width = 2 if ord(text[end]) > 0xFFFF else 1
            if units + width > limit:
                break
            units += width
            end += 1
        if end < len(text):
            boundary = text.rfind("\n", start, end)
            if boundary > start + (end - start) // 2:
                end = boundary + 1
        result.append(text[start:end])
        start = end
    return result


def format_result(result: dict) -> str:
    labels = {"llm": "Ответ по базе знаний", "excerpts": "Выдержки из источников", "refusal": "Недостаточно сведений", "service": "Проектный ментор"}
    text = labels.get(result["mode"], "Ответ") + "\n\n" + result["answer"]
    if result["sources"]:
        text += "\n\nИсточники:"
        for i, hit in enumerate(result["sources"], 1):
            source = hit["source"]
            page = f' · стр. {hit["page"]}' if hit.get("page") else ""
            if hit.get("page_end") and hit["page_end"] != hit.get("page"):
                page += f'–{hit["page_end"]}'
            section = f' · {hit["section"]}' if hit.get("section") else ""
            text += f'\n\n[{i}] {source["title"]}{section}{page}\n{source["url"]}'
    return text


async def send_text(message, text):
    for part in split_messages(text):
        await message.reply_text(part, parse_mode=None, link_preview_options=LinkPreviewOptions(is_disabled=True))


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    service = context.application.bot_data["service"]
    mode = "API-ключ LLM задан; доступность провайдера проверяется при запросе." if service.settings.api_key else "Сейчас доступен поиск с выдержками, без генерации LLM."
    await send_text(update.effective_message, HELP + "\n\n" + mode)


async def privacy_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await send_text(update.effective_message, PRIVACY)


async def sources_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    service = context.application.bot_data["service"]
    sources = await asyncio.to_thread(service.sources)
    text = "Материалы базы знаний:\n\n" + "\n\n".join(f'{s["title"]}\n{s["url"]}' for s in sources)
    await send_text(update.effective_message, text)


async def unsupported_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await send_text(update.effective_message, "Пока я принимаю только текстовые вопросы. Напишите вопрос сообщением; справка — /help.")


async def question_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    message = update.effective_message
    question = (message.text or "").strip()
    routed = service_message(question)
    if routed:
        await send_text(message, format_result(routed))
        return
    if not 3 <= len(question) <= 3000:
        await send_text(message, "Напишите вопрос длиной от 3 до 3000 символов.")
        return
    gate = context.application.bot_data["question_lock"]
    # The local baseline runs one retrieval/generation at a time, with no unbounded queue.
    if gate.locked():
        await send_text(message, "Сейчас обрабатываю другой вопрос. Отправьте свой вопрос немного позже.")
        return
    async with gate:
        try:
            await message.chat.send_action(ChatAction.TYPING)
        except TelegramError:
            pass  # Failure of the typing indicator must not prevent answering.
        await send_text(message, "Ищу подходящие материалы…")
        try:
            service = context.application.bot_data["service"]
            result = await asyncio.to_thread(service.ask, question)
        except Exception as exc:
            logger.warning("Question failed (%s)", type(exc).__name__)
            await send_text(message, "Не удалось обработать вопрос. Попробуйте ещё раз немного позже.")
            return
        await send_text(message, format_result(result))


async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE):
    # Never log Update or the exception body: they can contain message text or a bot token.
    error = context.error
    if isinstance(error, Conflict):
        logger.error("Telegram: остановите второй экземпляр бота или отключите прежний webhook.")
    else:
        logger.warning("Telegram error (%s)", type(error).__name__)


def create_application(settings: BotSettings, service=None) -> Application:
    service = service or MentorService(settings)

    async def startup(application):
        print("Загружаю базу знаний…", flush=True)
        await asyncio.to_thread(service.open)
        application.bot_data["question_lock"] = asyncio.Lock()
        try:
            await application.bot.set_my_commands([
                BotCommand("start", "Знакомство с ментором"), BotCommand("help", "Помощь"),
                BotCommand("sources", "Материалы базы знаний"), BotCommand("privacy", "Обработка данных")])
        except TelegramError:
            logger.warning("Меню команд не обновлено; команды доступны вручную.")
        print("Бот готов. Откройте его в Telegram и отправьте /start. Остановка: Ctrl+C.", flush=True)

    async def shutdown(application):
        service.close()

    application = (Application.builder().token(settings.token).concurrent_updates(8)
                   .post_init(startup).post_shutdown(shutdown).build())
    application.bot_data["service"] = service
    private = filters.ChatType.PRIVATE
    application.add_handler(CommandHandler(["start", "help"], help_command, filters=private))
    application.add_handler(CommandHandler("sources", sources_command, filters=private))
    application.add_handler(CommandHandler("privacy", privacy_command, filters=private))
    application.add_handler(MessageHandler(private & filters.TEXT & ~filters.COMMAND, question_message))
    application.add_handler(MessageHandler(private & filters.COMMAND, help_command))
    application.add_handler(MessageHandler(private & ~filters.TEXT, unsupported_message))
    application.add_error_handler(error_handler)
    return application


def main():
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    # HTTP client logs include Bot API URLs with embedded tokens; keep them disabled.
    logging.getLogger("httpx").setLevel(logging.CRITICAL)
    logging.getLogger("httpcore").setLevel(logging.CRITICAL)
    service = None
    try:
        settings = BotSettings.from_environment()
        service = MentorService(settings)
        print("Подключаюсь к Telegram…", flush=True)
        application = create_application(settings, service)
        application.run_polling(allowed_updates=["message"], drop_pending_updates=True, bootstrap_retries=0)
    except ConfigurationError as exc:
        print(f"Ошибка настройки: {exc}", flush=True)
        return 2
    except InvalidToken:
        print("Telegram отклонил токен. Проверьте TELEGRAM_BOT_TOKEN в .env.", flush=True)
        return 2
    except NetworkError:
        print("Не удалось подключиться к Telegram. Проверьте интернет и доступность api.telegram.org.", flush=True)
        return 1
    except Exception as exc:
        print(f"Не удалось запустить бота ({type(exc).__name__}). Проверьте настройки и перезапустите.", flush=True)
        return 1
    finally:
        if service is not None:
            service.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
