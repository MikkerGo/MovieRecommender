# bot.py (ИСПРАВЛЕННАЯ ВЕРСИЯ 2.0)

import logging
import os

from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes
import recommender
from dotenv import load_dotenv

load_dotenv()
# -----------------------------------------------------------------------------
BOT_TOKEN = os.getenv("BOT_TOKEN")
# -----------------------------------------------------------------------------

logging.basicConfig(format='%(asctime)s - %(name)s - %(levelname)s - %(message)s', level=logging.INFO)
logger = logging.getLogger(__name__)

def escape_markdown_v2(text: str) -> str:
    escape_chars = r'_*[]()~`>#+-=|{}.!'
    return ''.join(f'\\{char}' if char in escape_chars else char for char in text)

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user = update.effective_user
    welcome_text = f"""Привет, {user.mention_markdown_v2()}\! 👋

Я бот для рекомендации фильмов, работающий на самописном движке\.

Отправь мне название фильма на английском, и я подберу похожие\.
"""
    await update.message.reply_text(welcome_text, parse_mode='MarkdownV2')

async def handle_movie_request(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    movie_title_query = update.message.text
    logger.info(f"Получен запрос на фильм: {movie_title_query}")
    
    await update.message.reply_text(f"Ищу рекомендации для '{movie_title_query}'... 🎬")
    
    recommendations, matched_title = recommender.get_recommendations(movie_title_query)
    
    if matched_title:
        escaped_matched_title = escape_markdown_v2(matched_title)
        
        response = f"Нашел совпадение: *{escaped_matched_title}*\n\nВот что я рекомендую:\n\n"
        
        # *** ГЛАВНОЕ ИЗМЕНЕНИЕ ЗДЕСЬ ***
        # recommendations теперь - это список словарей.
        for i, movie_data in enumerate(recommendations, 1):
            title = movie_data['title']
            overview = movie_data['overview']

            # Обрезаем слишком длинные описания, чтобы не заспамить чат
            if len(overview) > 200:
                overview = overview[:200].rsplit(' ', 1)[0] + '...'
            
            # Если описание пустое, ставим заглушку
            if not overview:
                overview = "Описание отсутствует."

            # Экранируем все данные перед вставкой
            escaped_title = escape_markdown_v2(title)
            escaped_overview = escape_markdown_v2(overview)
            
            # Формируем красивый вывод: жирный заголовок и курсивное описание
            response += f"{i}\\. *{escaped_title}*\n"
            response += f"_{escaped_overview}_\n\n" # Добавляем пустую строку для разделения

        await update.message.reply_text(response, parse_mode='MarkdownV2')
    else:
        response = recommendations
        await update.message.reply_text(response)

async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    logger.error("Произошла ошибка при обработке обновления:", exc_info=context.error)
    if update and hasattr(update, 'effective_message'):
        try:
            await update.effective_message.reply_text("Что-то пошло не так. Попробуйте еще раз позже.")
        except Exception as e:
            logger.error(f"Не удалось отправить сообщение об ошибке пользователю: {e}")

def main() -> None:
    if not recommender.load_and_prepare_data():
        logger.error("Критическая ошибка: не удалось загрузить данные. Бот не будет запущен.")
        return

    application = Application.builder().token(BOT_TOKEN).build()
    application.add_handler(CommandHandler("start", start))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_movie_request))
    application.add_error_handler(error_handler)
    print("Бот запущен и готов к работе! Нажмите Ctrl+C для остановки.")
    application.run_polling()

if __name__ == '__main__':
    main()