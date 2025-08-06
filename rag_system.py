import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import pickle
import os
from typing import List, Dict, Tuple
from pdf_processor import DocumentChunk

class VectorStore:
    """FAISS-based vector store for efficient similarity search."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()
        self.index = None
        self.chunks = []
        self.embeddings = None
    
    def create_embeddings(self, chunks: List[DocumentChunk]) -> None:
        """Create embeddings for document chunks."""
        print("Creating embeddings...")
        
        # Extract text content from chunks
        texts = [chunk.content for chunk in chunks]
        
        # Generate embeddings
        embeddings = self.model.encode(texts, show_progress_bar=True)
        
        # Store chunks and embeddings
        self.chunks = chunks
        self.embeddings = embeddings
        
        # Create FAISS index
        self.index = faiss.IndexFlatIP(self.dimension)  # Inner product for cosine similarity
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings)
        
        # Add to index
        self.index.add(embeddings.astype(np.float32))
        
        print(f"Created embeddings for {len(chunks)} chunks")
    
    def search(self, query: str, k: int = 5) -> List[Tuple[DocumentChunk, float]]:
        """Search for similar chunks."""
        if self.index is None:
            raise ValueError("Vector store not initialized. Call create_embeddings first.")
        
        # Encode query
        query_embedding = self.model.encode([query])
        faiss.normalize_L2(query_embedding)
        
        # Search
        scores, indices = self.index.search(query_embedding.astype(np.float32), k)
        
        # Return results with chunks and scores
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.chunks):  # Ensure valid index
                results.append((self.chunks[idx], float(score)))
        
        return results
    
    def save(self, save_path: str) -> None:
        """Save vector store to disk."""
        os.makedirs(save_path, exist_ok=True)
        
        # Save FAISS index
        faiss.write_index(self.index, os.path.join(save_path, "faiss_index"))
        
        # Save chunks and embeddings
        with open(os.path.join(save_path, "chunks.pkl"), "wb") as f:
            pickle.dump(self.chunks, f)
        
        with open(os.path.join(save_path, "embeddings.pkl"), "wb") as f:
            pickle.dump(self.embeddings, f)
        
        print(f"Vector store saved to {save_path}")
    
    def load(self, load_path: str) -> None:
        """Load vector store from disk."""
        # Load FAISS index
        self.index = faiss.read_index(os.path.join(load_path, "faiss_index"))
        
        # Load chunks and embeddings
        with open(os.path.join(load_path, "chunks.pkl"), "rb") as f:
            self.chunks = pickle.load(f)
        
        with open(os.path.join(load_path, "embeddings.pkl"), "rb") as f:
            self.embeddings = pickle.load(f)
        
        print(f"Vector store loaded from {load_path}")

class RAGSystem:
    """Complete RAG system combining retrieval and generation."""
    
    def __init__(self, vector_store: VectorStore, llm_client):
        self.vector_store = vector_store
        self.llm_client = llm_client
    
    def retrieve_context(self, query: str, k: int = 5, min_score: float = 0.1) -> List[Dict]:
        """Retrieve relevant context for a query."""
        results = self.vector_store.search(query, k)
        
        # Filter by minimum score and format context
        context_chunks = []
        for chunk, score in results:
            if score >= min_score:
                context_chunks.append({
                    'content': chunk.content,
                    'page_number': chunk.page_number,
                    'score': score,
                    'chunk_id': chunk.chunk_id
                })
        
        return context_chunks
    
    def format_context(self, context_chunks: List[Dict]) -> str:
        """Format retrieved context for the prompt."""
        if not context_chunks:
            return "No relevant information found in the document."
        
        formatted_context = "RELEVANT INFORMATION FROM RGIPT ADMISSION BROCHURE:\n\n"
        
        for i, chunk in enumerate(context_chunks, 1):
            formatted_context += f"[Context {i}] (Page {chunk['page_number']}, Relevance: {chunk['score']:.2f})\n"
            formatted_context += f"{chunk['content']}\n\n"
        
        return formatted_context
    
    def generate_response(self, query: str, context_chunks: List[Dict]) -> Dict:
        """Generate response using retrieved context."""
        context = self.format_context(context_chunks)
        
        # Create an optimized prompt for RGIPT admission queries with Gemini 2.0 Flash
        prompt = f"""You are an expert assistant for RGIPT (Rajiv Gandhi Institute of Petroleum Technology) admissions. 
You have access to the official B.Tech Admission Brochure 2025 and should provide accurate, helpful information to prospective students.

INSTRUCTIONS:
1. Answer based ONLY on the provided context from the RGIPT admission brochure
2. Be specific, accurate, and comprehensive in your responses
3. If information is not available in the context, clearly state this
4. Include relevant details like dates, eligibility criteria, procedures, etc.
5. Maintain a helpful and professional tone
6. Reference page numbers when providing specific information
7. Format your response with clear headings and bullet points when appropriate
8. Provide actionable guidance for students

CONTEXT FROM RGIPT ADMISSION BROCHURE:
{context}

STUDENT QUERY: {query}

RESPONSE (provide a detailed, accurate answer based on the admission brochure):"""

        try:
            # Configure generation parameters for Gemini 2.0 Flash
            generation_config = {
                "temperature": 0.3,  # Lower temperature for more factual responses
                "top_p": 0.9,
                "top_k": 40,
                "max_output_tokens": 8192,
            }
            
            response = self.llm_client.generate_content(
                prompt,
                generation_config=generation_config
            )
            
            return {
                'answer': response.text,
                'context_used': context_chunks,
                'sources': list(set([f"Page {chunk['page_number']}" for chunk in context_chunks]))
            }
        except Exception as e:
            return {
                'answer': f"I apologize, but I encountered an error while generating a response: {str(e)}",
                'context_used': context_chunks,
                'sources': []
            }
    
    def query(self, question: str, k: int = 5) -> Dict:
        """Complete RAG query pipeline."""
        # Retrieve relevant context
        context_chunks = self.retrieve_context(question, k)
        
        # Generate response
        response = self.generate_response(question, context_chunks)
        
        return response
