# Configuration file for the RAG chatbot

# PDF Processing Configuration
CHUNK_SIZE = 1000  # Target tokens per chunk
CHUNK_OVERLAP = 200  # Overlap tokens between chunks

# Embedding Model Configuration
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # SentenceTransformers model

# Retrieval Configuration
DEFAULT_K = 5  # Number of chunks to retrieve
MIN_SIMILARITY_SCORE = 0.1  # Minimum similarity threshold

# Gemini Configuration
GEMINI_MODEL = "gemini-2.0-flash"  # Updated to Gemini 2.0 Flash
MAX_TOKENS = 8192  # Maximum tokens in response (increased for 2.0 Flash)

# File Paths
PDF_PATH = "Brochure_Btech_Admission 2025.pdf"
VECTOR_STORE_PATH = "vector_store"
ENV_FILE = ".env"

# Streamlit Configuration
PAGE_TITLE = "RGIPT Admission Assistant"
PAGE_ICON = "🎓"

# System Prompts
SYSTEM_PROMPT_TEMPLATE = """You are an expert assistant for RGIPT (Rajiv Gandhi Institute of Petroleum Technology) admissions. 
You have access to the official B.Tech Admission Brochure 2025 and should provide accurate, helpful information to prospective students.

INSTRUCTIONS:
1. Answer based ONLY on the provided context from the RGIPT admission brochure
2. Be specific, accurate, and comprehensive in your responses
3. If information is not available in the context, clearly state this
4. Include relevant details like dates, eligibility criteria, procedures, etc.
5. Maintain a helpful and professional tone
6. Reference page numbers when providing specific information

CONTEXT FROM RGIPT ADMISSION BROCHURE:
{context}

STUDENT QUERY: {query}

RESPONSE (provide a detailed, accurate answer based on the admission brochure):"""

# Sample Questions for UI
SAMPLE_QUESTIONS = [
    "What are the eligibility criteria for B.Tech admission?",
    "What is the application process and deadlines?",
    "What are the available B.Tech programs?",
    "What are the fees for B.Tech programs?",
    "What is the JEE Main cutoff for RGIPT?",
    "What are the hostel facilities available?",
    "How is the placement record of RGIPT?",
    "What documents are required for admission?",
    "What is the seat matrix for different categories?",
    "What are the scholarship opportunities available?"
]
