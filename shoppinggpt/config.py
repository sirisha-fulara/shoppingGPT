# config.py
import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY not found in environment variables")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PRODUCT_PATH = os.path.join(BASE_DIR, "data", "products.db")
DATA_TEXT_PATH = os.path.join(BASE_DIR, "data", "policy.txt")
STORE_DIRECTORY = os.path.join(BASE_DIR, "data", "datastore")

EMBEDDINGS = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001",
    google_api_key=GOOGLE_API_KEY
)
