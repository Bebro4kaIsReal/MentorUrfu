"""Command-line demonstration: question -> search -> answer."""
import argparse
import os

from dotenv import load_dotenv

from .service import BotSettings, MentorService


def main():
    parser = argparse.ArgumentParser(description="Проектный ментор: вопрос → поиск → ответ")
    parser.add_argument("question")
    args = parser.parse_args()
    settings = BotSettings.from_environment(require_token=False)
    service = MentorService(settings)
    try:
        service.open()
        result = service.ask(args.question)
        print(result["answer"])
        for i, hit in enumerate(result["sources"], 1):
            print(f'[{i}] {hit["source"]["title"]}; страница {hit["page"] or "веб"}; {hit["source"]["url"]}')
    finally:
        service.close()


if __name__ == "__main__":
    main()
