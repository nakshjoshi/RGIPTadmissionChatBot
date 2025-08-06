import pypdf
import pdfplumber
import re
from typing import List, Dict, Tuple
from dataclasses import dataclass
import tiktoken

@dataclass
class DocumentChunk:
    content: str
    page_number: int
    chunk_id: str
    metadata: Dict

class PDFProcessor:
    """Advanced PDF processing with intelligent chunking for RAG applications."""
    
    def __init__(self, chunk_size: int = 1000, overlap: int = 200):
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.encoding = tiktoken.get_encoding("cl100k_base")
    
    def extract_text_from_pdf(self, pdf_path: str) -> List[Dict]:
        """Extract text from PDF with page-level metadata using multiple methods."""
        pages = []
        
        try:
            # Try pdfplumber first (better for structured PDFs)
            with pdfplumber.open(pdf_path) as pdf:
                for page_num, page in enumerate(pdf.pages):
                    text = page.extract_text()
                    if text:
                        # Clean and preprocess text
                        text = self._clean_text(text)
                        
                        if text.strip():  # Only include pages with meaningful content
                            pages.append({
                                'page_number': page_num + 1,
                                'content': text,
                                'word_count': len(text.split()),
                                'extraction_method': 'pdfplumber'
                            })
                    
        except Exception as e:
            print(f"pdfplumber failed: {e}, trying pypdf...")
            
            # Fallback to pypdf
            try:
                with open(pdf_path, 'rb') as file:
                    pdf_reader = pypdf.PdfReader(file)
                    
                    for page_num, page in enumerate(pdf_reader.pages):
                        text = page.extract_text()
                        if text:
                            # Clean and preprocess text
                            text = self._clean_text(text)
                            
                            if text.strip():  # Only include pages with meaningful content
                                pages.append({
                                    'page_number': page_num + 1,
                                    'content': text,
                                    'word_count': len(text.split()),
                                    'extraction_method': 'pypdf'
                                })
                                
            except Exception as e2:
                print(f"Both PDF extraction methods failed: {e2}")
                raise Exception(f"Could not extract text from PDF: {e2}")
        
        if not pages:
            raise Exception("No text could be extracted from the PDF")
            
        print(f"Successfully extracted text from {len(pages)} pages")
        return pages
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize extracted text."""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove page numbers and headers/footers (common patterns)
        text = re.sub(r'\bPage \d+\b', '', text, flags=re.IGNORECASE)
        text = re.sub(r'\b\d+\s*$', '', text)  # Remove trailing page numbers
        
        # Fix common OCR issues
        text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)  # Add space between lowercase-uppercase
        text = re.sub(r'(\d)([A-Za-z])', r'\1 \2', text)  # Add space between digit-letter
        
        # Remove excessive punctuation
        text = re.sub(r'[.]{3,}', '...', text)
        text = re.sub(r'[-]{3,}', '---', text)
        
        return text.strip()
    
    def count_tokens(self, text: str) -> int:
        """Count tokens using tiktoken encoding."""
        return len(self.encoding.encode(text))
    
    def semantic_chunking(self, pages: List[Dict]) -> List[DocumentChunk]:
        """Create semantic chunks with optimized overlap."""
        chunks = []
        chunk_id = 0
        
        for page in pages:
            page_content = page['content']
            page_num = page['page_number']
            
            # Split into sentences for better semantic boundaries
            sentences = self._split_into_sentences(page_content)
            
            current_chunk = ""
            current_tokens = 0
            
            for sentence in sentences:
                sentence_tokens = self.count_tokens(sentence)
                
                # Check if adding this sentence would exceed chunk size
                if current_tokens + sentence_tokens > self.chunk_size and current_chunk:
                    # Save current chunk
                    chunk = DocumentChunk(
                        content=current_chunk.strip(),
                        page_number=page_num,
                        chunk_id=f"chunk_{chunk_id}",
                        metadata={
                            'token_count': current_tokens,
                            'source_page': page_num,
                            'chunk_index': chunk_id
                        }
                    )
                    chunks.append(chunk)
                    chunk_id += 1
                    
                    # Start new chunk with overlap
                    overlap_text = self._get_overlap_text(current_chunk, self.overlap)
                    current_chunk = overlap_text + " " + sentence
                    current_tokens = self.count_tokens(current_chunk)
                else:
                    current_chunk += " " + sentence if current_chunk else sentence
                    current_tokens += sentence_tokens
            
            # Add remaining content as final chunk for this page
            if current_chunk.strip():
                chunk = DocumentChunk(
                    content=current_chunk.strip(),
                    page_number=page_num,
                    chunk_id=f"chunk_{chunk_id}",
                    metadata={
                        'token_count': current_tokens,
                        'source_page': page_num,
                        'chunk_index': chunk_id
                    }
                )
                chunks.append(chunk)
                chunk_id += 1
        
        return chunks
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences with improved handling."""
        # Split on common sentence endings
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        # Further split very long sentences on semicolons and conjunctions
        refined_sentences = []
        for sentence in sentences:
            if len(sentence.split()) > 50:  # If sentence is too long
                # Use simpler patterns to avoid regex issues
                sub_sentences = re.split(r';\s+', sentence)
                # Split further on commas followed by conjunctions
                final_sentences = []
                for sub in sub_sentences:
                    parts = re.split(r',\s+(?:and|but|or|however|therefore|moreover)\s+', sub)
                    final_sentences.extend(parts)
                refined_sentences.extend(final_sentences)
            else:
                refined_sentences.append(sentence)
        
        return [s.strip() for s in refined_sentences if s.strip()]
    
    def _get_overlap_text(self, text: str, overlap_tokens: int) -> str:
        """Get the last N tokens worth of text for overlap."""
        words = text.split()
        
        # Estimate words needed (rough approximation: 1 token ≈ 0.75 words)
        estimated_words = int(overlap_tokens * 0.75)
        
        if len(words) <= estimated_words:
            return text
        
        overlap_words = words[-estimated_words:]
        overlap_text = " ".join(overlap_words)
        
        # Ensure we don't exceed token limit
        while self.count_tokens(overlap_text) > overlap_tokens and overlap_words:
            overlap_words.pop(0)
            overlap_text = " ".join(overlap_words)
        
        return overlap_text
    
    def process_document(self, pdf_path: str) -> List[DocumentChunk]:
        """Main method to process PDF and return optimized chunks."""
        print(f"Processing PDF: {pdf_path}")
        
        # Extract text from PDF
        pages = self.extract_text_from_pdf(pdf_path)
        print(f"Extracted text from {len(pages)} pages")
        
        # Create semantic chunks
        chunks = self.semantic_chunking(pages)
        print(f"Created {len(chunks)} chunks")
        
        # Print statistics
        total_tokens = sum(chunk.metadata['token_count'] for chunk in chunks)
        avg_tokens = total_tokens / len(chunks) if chunks else 0
        
        print(f"Total tokens: {total_tokens}")
        print(f"Average tokens per chunk: {avg_tokens:.1f}")
        print(f"Chunk size target: {self.chunk_size}")
        print(f"Overlap: {self.overlap} tokens")
        
        return chunks
