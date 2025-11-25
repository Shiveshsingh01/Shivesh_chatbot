import os
from dotenv import load_dotenv

load_dotenv() # Load environment variables from .env file

# Pinecone
OPENWEATHERMAP_API_KEY= os.getenv("OPENWEATHERMAP_API_KEY")
# Groq
GROQ_API_KEY = os.getenv("GROQ_API_KEY")



# Embedding Model
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# Paths (adjust as needed)
DOC_SOURCE_DIR = os.getenv("DOC_SOURCE_DIR", "data")