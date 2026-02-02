from dotenv import load_dotenv
import os

load_dotenv()  # load variables from .env

api_key = os.getenv("OPENAI_API_KEY")
print("Your API key is loaded:", api_key[:6] + "..." if api_key else "Not found")
