import os

from dotenv import load_dotenv
from google import genai


MODEL_NAME = "gemini-3.8-flash"


def create_gemini_client() -> genai.Client:
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY in the environment or .env file.")
    return genai.Client(api_key=api_key)