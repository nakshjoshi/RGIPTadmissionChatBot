#!/usr/bin/env python3
"""
Test script for RGIPT Admission Chatbot
This script runs comprehensive tests to ensure the system works correctly.
"""

import os
import sys
import time
from dotenv import load_dotenv
import google.generativeai as genai
from pdf_processor import PDFProcessor
from rag_system import VectorStore, RAGSystem

def test_pdf_processing():
    """Test PDF processing functionality."""
    print("🧪 Testing PDF Processing...")
    
    pdf_path = "Brochure_Btech_Admission 2025.pdf"
    if not os.path.exists(pdf_path):
        print(f"❌ PDF file not found: {pdf_path}")
        return False
    
    try:
        processor = PDFProcessor(chunk_size=500, overlap=100)  # Smaller chunks for testing
        chunks = processor.process_document(pdf_path)
        
        if not chunks:
            print("❌ No chunks created from PDF")
            return False
        
        print(f"✅ Successfully created {len(chunks)} chunks")
        
        # Test chunk quality
        avg_length = sum(len(chunk.content) for chunk in chunks) / len(chunks)
        print(f"📊 Average chunk length: {avg_length:.1f} characters")
        
        # Show sample chunk
        if chunks:
            print(f"📄 Sample chunk preview: {chunks[0].content[:100]}...")
        
        return True
        
    except Exception as e:
        print(f"❌ Error in PDF processing: {e}")
        return False

def test_vector_store():
    """Test vector store functionality."""
    print("\n🧪 Testing Vector Store...")
    
    try:
        # Create a simple test
        vector_store = VectorStore()
        
        # Create test chunks
        from pdf_processor import DocumentChunk
        test_chunks = [
            DocumentChunk(
                content="RGIPT offers B.Tech programs in various engineering disciplines including Petroleum Engineering, Chemical Engineering, and Computer Science.",
                page_number=1,
                chunk_id="test_1",
                metadata={'token_count': 20}
            ),
            DocumentChunk(
                content="The eligibility criteria for B.Tech admission requires JEE Main qualification with minimum marks as specified by the institute.",
                page_number=2,
                chunk_id="test_2",
                metadata={'token_count': 18}
            )
        ]
        
        # Create embeddings
        vector_store.create_embeddings(test_chunks)
        
        # Test search
        results = vector_store.search("What are the B.Tech programs offered?", k=2)
        
        if not results:
            print("❌ No search results returned")
            return False
        
        print(f"✅ Vector store search working - found {len(results)} results")
        
        # Show search result
        best_result = results[0]
        print(f"🔍 Best match score: {best_result[1]:.3f}")
        print(f"📄 Content preview: {best_result[0].content[:80]}...")
        
        return True
        
    except Exception as e:
        print(f"❌ Error in vector store test: {e}")
        return False

def test_gemini_integration():
    """Test Gemini API integration."""
    print("\n🧪 Testing Gemini Integration...")
    
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    
    if not api_key or api_key == "your_gemini_api_key_here":
        print("❌ Gemini API key not configured")
        return False
    
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-pro')
        
        # Test simple generation
        response = model.generate_content("What is RGIPT? Answer in one sentence.")
        
        if not response.text:
            print("❌ No response from Gemini")
            return False
        
        print("✅ Gemini API working")
        print(f"📝 Sample response: {response.text[:100]}...")
        
        return True
        
    except Exception as e:
        print(f"❌ Error with Gemini API: {e}")
        return False

def test_rag_pipeline():
    """Test the complete RAG pipeline."""
    print("\n🧪 Testing Complete RAG Pipeline...")
    
    try:
        # Load environment
        load_dotenv()
        api_key = os.getenv("GEMINI_API_KEY")
        genai.configure(api_key=api_key)
        
        # Initialize components
        pdf_processor = PDFProcessor(chunk_size=500, overlap=100)
        vector_store = VectorStore()
        
        # Process a small sample
        pdf_path = "Brochure_Btech_Admission 2025.pdf"
        chunks = pdf_processor.process_document(pdf_path)
        
        # Take only first 10 chunks for quick testing
        test_chunks = chunks[:10] if len(chunks) > 10 else chunks
        
        # Create embeddings
        vector_store.create_embeddings(test_chunks)
        
        # Initialize RAG system
        llm_client = genai.GenerativeModel('gemini-pro')
        rag_system = RAGSystem(vector_store, llm_client)
        
        # Test queries
        test_queries = [
            "What is RGIPT?",
            "What are the admission requirements?",
            "What programs are offered?"
        ]
        
        print("🔍 Testing RAG queries...")
        for i, query in enumerate(test_queries, 1):
            print(f"\nQuery {i}: {query}")
            
            response = rag_system.query(query, k=3)
            
            if not response['answer']:
                print(f"❌ No answer for query: {query}")
                return False
            
            print(f"✅ Answer generated ({len(response['answer'])} chars)")
            print(f"📚 Sources: {len(response['sources'])}")
            print(f"📄 Preview: {response['answer'][:80]}...")
        
        print("\n✅ RAG pipeline test successful!")
        return True
        
    except Exception as e:
        print(f"❌ Error in RAG pipeline test: {e}")
        return False

def performance_benchmark():
    """Run performance benchmarks."""
    print("\n⚡ Running Performance Benchmarks...")
    
    try:
        load_dotenv()
        api_key = os.getenv("GEMINI_API_KEY")
        genai.configure(api_key=api_key)
        
        # Test query speed
        vector_store = VectorStore()
        if os.path.exists("vector_store"):
            vector_store.load("vector_store")
            
            # Benchmark search speed
            start_time = time.time()
            results = vector_store.search("admission requirements", k=5)
            search_time = time.time() - start_time
            
            print(f"🔍 Vector search time: {search_time:.3f} seconds")
            
            # Benchmark full RAG query
            llm_client = genai.GenerativeModel('gemini-pro')
            rag_system = RAGSystem(vector_store, llm_client)
            
            start_time = time.time()
            response = rag_system.query("What are the eligibility criteria?", k=3)
            total_time = time.time() - start_time
            
            print(f"🤖 Full RAG query time: {total_time:.3f} seconds")
            print(f"📊 Response length: {len(response['answer'])} characters")
            
        else:
            print("⚠️ Vector store not found - skipping performance test")
        
        return True
        
    except Exception as e:
        print(f"❌ Error in performance benchmark: {e}")
        return False

def main():
    """Run all tests."""
    print("🧪 RGIPT Chatbot Test Suite")
    print("=" * 40)
    
    tests = [
        ("PDF Processing", test_pdf_processing),
        ("Vector Store", test_vector_store),
        ("Gemini Integration", test_gemini_integration),
        ("RAG Pipeline", test_rag_pipeline),
        ("Performance Benchmark", performance_benchmark)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        try:
            if test_func():
                passed += 1
                print(f"✅ {test_name} PASSED")
            else:
                print(f"❌ {test_name} FAILED")
        except Exception as e:
            print(f"❌ {test_name} ERROR: {e}")
    
    print("\n" + "=" * 60)
    print(f"📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Your chatbot is ready to use.")
        print("\nTo start the chatbot, run:")
        print("streamlit run app.py")
    else:
        print("⚠️ Some tests failed. Please check the errors above.")
        print("Make sure you have:")
        print("1. Installed all requirements (pip install -r requirements.txt)")
        print("2. Set up your .env file with GEMINI_API_KEY")
        print("3. Placed the PDF file in the correct location")

if __name__ == "__main__":
    main()
