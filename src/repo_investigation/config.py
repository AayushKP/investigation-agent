import os

from dotenv import load_dotenv
from google import genai

load_dotenv()


def get_gemini_client():
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing. Check your .env file.")

    return genai.Client(api_key=api_key)


GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
