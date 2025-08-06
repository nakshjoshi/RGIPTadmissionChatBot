# RGIPT Admission Brochure Chatbot

A RAG-based chatbot for RGIPT (Rajiv Gandhi Institute of Petroleum Technology) B.Tech Admission Brochure 2025, powered by Google's Gemini AI.

## Features

- 🤖 AI-powered chatbot using Google Gemini API
- 📚 RAG (Retrieval Augmented Generation) for accurate, contextual responses
- 📄 PDF document processing and intelligent chunking
- 🔍 Semantic search with FAISS vector database
- 💬 Interactive Streamlit web interface
- 🎯 Optimized for admission-related queries

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Create a `.env` file with your Gemini API key:
```
GEMINI_API_KEY=your_gemini_api_key_here
```

3. Run the application:
```bash
streamlit run app.py
```

## Usage

- Ask questions about RGIPT admissions, courses, eligibility, fees, etc.
- The chatbot will provide accurate answers based on the official brochure
- Sources are provided for transparency and verification

## Technical Details

- **Chunking Strategy**: Semantic chunking with 1000 token chunks and 200 token overlap
- **Embeddings**: SentenceTransformers all-MiniLM-L6-v2
- **Vector Store**: FAISS for fast similarity search
- **LLM**: Google Gemini Pro for response generation
- **Frontend**: Streamlit for interactive web interface
