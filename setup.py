#!/usr/bin/env python3
"""
Setup script for RGIPT Admission Chatbot
This script handles the initial setup and testing of the RAG system.
"""

import os
import sys
import google.generativeai as genai
from pdf_processor import PDFProcessor
from rag_system import VectorStore, RAGSystem
import config

def check_dependencies():
    """Check if all required dependencies are installed."""
    required_packages = [
        'streamlit', 'google.generativeai', 'pypdf', 
        'pdfplumber', 'faiss', 'sentence_transformers',
        'numpy', 'pandas', 'dotenv', 'tiktoken'
    ]
    
    missing_packages = []
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print(f"❌ Missing packages: {', '.join(missing_packages)}")
        print("Please install them using: pip install streamlit google-generativeai pypdf pdfplumber sentence-transformers faiss-cpu python-dotenv tiktoken")
        return False
    
    print("✅ All dependencies are installed!")
    return True

def check_api_key():
    """Check if Gemini API key is configured."""
    api_key = None
    
    # Try to load from secrets.toml file first
    secrets_path = os.path.join(".streamlit", "secrets.toml")
    if os.path.exists(secrets_path):
        try:
            import toml
            with open(secrets_path, 'r') as f:
                secrets = toml.load(f)
                api_key = secrets.get("general", {}).get("GEMINI_API_KEY")
                print("✅ Found API key in secrets.toml")
        except Exception as e:
            print(f"⚠️ Could not read secrets.toml: {e}")
    
    # Fallback to environment variable
    if not api_key:
        api_key = os.getenv("GEMINI_API_KEY")
        if api_key:
            print("✅ Found API key in environment variables")
    
    if not api_key or api_key == "your_gemini_api_key_here":
        print("❌ Gemini API key not configured!")
        print("Please:")
        print("1. Create .streamlit/secrets.toml with:")
        print('   [general]')
        print('   GEMINI_API_KEY = "your_actual_api_key"')
        print("2. Or set environment variable GEMINI_API_KEY")
        print("3. Get your API key from: https://makersuite.google.com/app/apikey")
        return False
    
    # Test the API key
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(config.GEMINI_MODEL)
        response = model.generate_content("Hello, test Gemini 2.0 Flash")
        print("✅ Gemini 2.0 Flash API key is working!")
        return True
    except Exception as e:
        print(f"❌ Error with Gemini API: {e}")
        return False

def check_pdf():
    """Check if the PDF file exists."""
    pdf_path = "Brochure_Btech_Admission 2025.pdf"
    if not os.path.exists(pdf_path):
        print(f"❌ PDF file '{pdf_path}' not found!")
        print("Please ensure the RGIPT admission brochure is in the current directory.")
        return False
    
    print("✅ PDF file found!")
    return True

def setup_vector_store():
    """Setup the vector store with the PDF content."""
    pdf_path = config.PDF_PATH
    vector_store_path = config.VECTOR_STORE_PATH
    
    # Check if vector store already exists
    if os.path.exists(vector_store_path) and os.path.exists(os.path.join(vector_store_path, "faiss_index")):
        print("✅ Vector store already exists!")
        return True
    
    print("🔄 Setting up vector store...")
    
    try:
        # Initialize processor with configuration
        pdf_processor = PDFProcessor(chunk_size=config.CHUNK_SIZE, overlap=config.CHUNK_OVERLAP)
        
        # Process PDF
        print("📄 Processing PDF...")
        chunks = pdf_processor.process_document(pdf_path)
        
        # Create vector store with configuration
        print("🔍 Creating embeddings...")
        vector_store = VectorStore(model_name=config.EMBEDDING_MODEL)
        vector_store.create_embeddings(chunks)
        
        # Save vector store
        print("💾 Saving vector store...")
        vector_store.save(vector_store_path)
        
        print("✅ Vector store setup complete!")
        return True
        
    except Exception as e:
        print(f"❌ Error setting up vector store: {e}")
        return False

def test_rag_system():
    """Test the complete RAG system."""
    print("🧪 Testing RAG system...")
    
    try:
        # Get API key
        api_key = None
        secrets_path = os.path.join(".streamlit", "secrets.toml")
        if os.path.exists(secrets_path):
            try:
                import toml
                with open(secrets_path, 'r') as f:
                    secrets = toml.load(f)
                    api_key = secrets.get("general", {}).get("GEMINI_API_KEY")
            except:
                pass
        
        if not api_key:
            api_key = os.getenv("GEMINI_API_KEY")
        
        genai.configure(api_key=api_key)
        
        # Initialize components
        vector_store = VectorStore(model_name=config.EMBEDDING_MODEL)
        vector_store.load(config.VECTOR_STORE_PATH)
        
        llm_client = genai.GenerativeModel(config.GEMINI_MODEL)
        rag_system = RAGSystem(vector_store, llm_client)
        
        # Test query
        test_question = "What are the eligibility criteria for B.Tech admission?"
        print(f"🔍 Testing with question: '{test_question}'")
        
        response = rag_system.query(test_question)
        
        print("✅ RAG system test successful!")
        print(f"📝 Response preview: {response['answer'][:200]}...")
        print(f"📚 Sources found: {len(response['sources'])}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error testing RAG system: {e}")
        return False

def main():
    """Main setup function."""
    print("🚀 RGIPT Admission Chatbot Setup")
    print("=" * 40)
    
    # Check all requirements
    steps = [
        ("Checking dependencies", check_dependencies),
        ("Checking PDF file", check_pdf),
        ("Checking API key", check_api_key),
        ("Setting up vector store", setup_vector_store),
        ("Testing RAG system", test_rag_system)
    ]
    
    for step_name, step_func in steps:
        print(f"\n🔄 {step_name}...")
        if not step_func():
            print(f"\n❌ Setup failed at: {step_name}")
            sys.exit(1)
    
    print("\n" + "=" * 40)
    print("🎉 Setup completed successfully!")
    print("\nYou can now run the chatbot with:")
    print("streamlit run app.py")
    print("\n📖 For more information, check README.md")

if __name__ == "__main__":
    main()
