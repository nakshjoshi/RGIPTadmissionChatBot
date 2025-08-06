import streamlit as st
import google.generativeai as genai
import os
from pdf_processor import PDFProcessor
from rag_system import VectorStore, RAGSystem
import time
import config  # Import configuration

# Page configuration
st.set_page_config(
    page_title=config.PAGE_TITLE,
    page_icon=config.PAGE_ICON,
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    /* Hide Streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Main app background */
    .main {
        background-color: #f5f7fa;
    }
    
    .main > div {
        padding-top: 1rem;
        padding-bottom: 2rem;
        max-width: 1200px;
        margin: 0 auto;
    }
    
    /* Header with modern design */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2.5rem;
        border-radius: 20px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(102, 126, 234, 0.3);
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    .main-header h1 {
        margin: 0;
        font-size: 2.5rem;
        font-weight: 700;
        text-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
    }
    
    .main-header p {
        margin: 0.5rem 0 0 0;
        opacity: 0.95;
        font-size: 1.1rem;
    }
    
    /* Chat container */
    .chat-container {
        max-width: 100%;
        margin: 1rem 0;
    }
    
    /* Chat message styling with better colors */
    .chat-message {
        padding: 1.5rem;
        border-radius: 15px;
        margin: 1.5rem 0;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.08);
        line-height: 1.7;
        font-size: 1rem;
        border: 1px solid rgba(0, 0, 0, 0.05);
    }
    
    .user-message {
        background: linear-gradient(135deg, #e8f4f8 0%, #d1ecf1 100%);
        border-left: 5px solid #17a2b8;
        margin-left: 2rem;
        color: #0c5460;
    }
    
    .assistant-message {
        background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
        border-left: 5px solid #28a745;
        margin-right: 2rem;
        color: #155724;
    }
    
    .chat-message strong {
        color: #2c3e50;
        font-weight: 600;
        font-size: 1.1rem;
    }
    
    /* Source info with better visibility */
    .source-info {
        background: linear-gradient(135deg, #fff3cd 0%, #ffeaa7 100%);
        padding: 1rem;
        border-radius: 10px;
        margin-top: 1rem;
        font-size: 0.95rem;
        border-left: 4px solid #ffc107;
        color: #856404;
        font-weight: 500;
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background: linear-gradient(180deg, #f8f9fa 0%, #e9ecef 100%);
    }
    
    /* Better button styling */
    .stButton > button {
        background: linear-gradient(135deg, #007bff 0%, #0056b3 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.7rem 1.2rem;
        font-weight: 600;
        font-size: 0.9rem;
        transition: all 0.3s ease;
        box-shadow: 0 2px 10px rgba(0, 123, 255, 0.3);
        width: 100%;
        margin: 0.2rem 0;
    }
    
    .stButton > button:hover {
        background: linear-gradient(135deg, #0056b3 0%, #004085 100%);
        transform: translateY(-2px);
        box-shadow: 0 4px 15px rgba(0, 123, 255, 0.4);
    }
    
    /* Enhanced chat input area - VERY VISIBLE */
    .stChatInput {
        position: fixed !important;
        bottom: 20px !important;
        left: 50% !important;
        transform: translateX(-50%) !important;
        width: calc(100% - 400px) !important;
        z-index: 999 !important;
        background: white !important;
        border-radius: 15px !important;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.15) !important;
        border: 2px solid #007bff !important;
        padding: 10px !important;
    }
    
    .stChatInput > div {
        background: white !important;
        border-radius: 15px !important;
    }
    
    .stChatInput > div > div {
        background: white !important;
        border-radius: 15px !important;
    }
    
    .stChatInput > div > div > textarea {
        border-radius: 15px !important;
        border: 2px solid #007bff !important;
        padding: 15px !important;
        font-size: 1.1rem !important;
        background: white !important;
        color: #2c3e50 !important;
        min-height: 60px !important;
        box-shadow: inset 0 2px 5px rgba(0, 0, 0, 0.05) !important;
    }
    
    .stChatInput > div > div > textarea:focus {
        border-color: #28a745 !important;
        box-shadow: 0 0 0 4px rgba(40, 167, 69, 0.2) !important;
        outline: none !important;
    }
    
    .stChatInput > div > div > textarea::placeholder {
        color: #6c757d !important;
        font-size: 1rem !important;
    }
    
    /* Chat input button */
    .stChatInput button {
        background: linear-gradient(135deg, #28a745 0%, #20c997 100%) !important;
        border: none !important;
        border-radius: 10px !important;
        color: white !important;
        font-weight: 600 !important;
        padding: 10px 15px !important;
        box-shadow: 0 2px 10px rgba(40, 167, 69, 0.3) !important;
    }
    
    .stChatInput button:hover {
        background: linear-gradient(135deg, #218838 0%, #1e7e34 100%) !important;
        transform: translateY(-1px) !important;
    }
    
    /* Spinner styling */
    .stSpinner > div {
        border-top-color: #007bff !important;
        border-right-color: transparent !important;
        border-bottom-color: transparent !important;
        border-left-color: transparent !important;
    }
    
    /* Alert styling */
    .stAlert {
        border-radius: 12px;
        margin: 1rem 0;
        border: none;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
    }
    
    .stAlert[data-baseweb="notification"] {
        background: linear-gradient(135deg, #d1ecf1 0%, #bee5eb 100%);
        color: #0c5460;
    }
    
    /* Footer styling */
    .footer {
        margin-top: 4rem;
        margin-bottom: 100px;
        padding: 2rem;
        text-align: center;
        color: #6c757d;
        font-size: 0.9rem;
        border-top: 2px solid #e9ecef;
        background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
        border-radius: 15px;
    }
    
    /* Slider styling */
    .stSlider > div > div > div {
        background: linear-gradient(135deg, #007bff 0%, #0056b3 100%);
    }
    
    /* Add padding to main content to avoid overlap with fixed input */
    .main .block-container {
        padding-bottom: 150px !important;
    }
    
    /* Responsive design */
    @media (max-width: 768px) {
        .stChatInput {
            width: calc(100% - 40px) !important;
        }
        
        .main-header {
            padding: 1.5rem;
            margin: 1rem;
        }
        
        .main-header h1 {
            font-size: 2rem;
        }
        
        .chat-message {
            margin-left: 0.5rem;
            margin-right: 0.5rem;
        }
        
        .user-message {
            margin-left: 0.5rem;
        }
        
        .assistant-message {
            margin-right: 0.5rem;
        }
    }
    
    /* Ensure visibility of all interactive elements */
    .stSelectbox, .stSlider, .stButton {
        margin: 0.5rem 0;
    }
    
    /* Header spacing fix */
    .stMarkdown h2, .stMarkdown h3 {
        color: #2c3e50;
        font-weight: 600;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

def initialize_rag_system():
    """Initialize the RAG system with caching."""
    
    # Check if API key is available from Streamlit secrets
    try:
        api_key = st.secrets["general"]["GEMINI_API_KEY"]
    except KeyError:
        st.error("❌ **Gemini API Key Not Found!**")
        st.markdown("""
        **For local development:**
        1. Create a `.streamlit/secrets.toml` file in your project directory
        2. Add your Gemini API key:
        ```toml
        [general]
        GEMINI_API_KEY = "your_api_key_here"
        ```
        
        **For Streamlit Cloud deployment:**
        1. Go to your app settings in Streamlit Cloud
        2. Add the secret in the "Secrets" section
        3. Use the same format as above
        
        **Get your API key from:** [Google AI Studio](https://makersuite.google.com/app/apikey)
        """)
        st.stop()
    
    if not api_key:
        st.error("❌ **Empty Gemini API Key!** Please check your secrets configuration.")
        st.stop()
    
    # Configure Gemini
    genai.configure(api_key=api_key)
    
    # Initialize components with configuration
    pdf_processor = PDFProcessor(chunk_size=config.CHUNK_SIZE, overlap=config.CHUNK_OVERLAP)
    vector_store = VectorStore(model_name=config.EMBEDDING_MODEL)
    
    # PDF path from configuration
    pdf_path = config.PDF_PATH
    vector_store_path = config.VECTOR_STORE_PATH
    
    # Check if vector store exists
    if os.path.exists(vector_store_path) and os.path.exists(os.path.join(vector_store_path, "faiss_index")):
        st.info("Loading existing vector store...")
        vector_store.load(vector_store_path)
    else:
        if os.path.exists(pdf_path):
            with st.spinner("Processing PDF and creating embeddings... This may take a few minutes."):
                # Process PDF
                chunks = pdf_processor.process_document(pdf_path)
                
                # Create embeddings
                vector_store.create_embeddings(chunks)
                
                # Save vector store
                vector_store.save(vector_store_path)
                
            st.success("PDF processed and vector store created successfully!")
        else:
            st.error(f"PDF file '{pdf_path}' not found. Please ensure the brochure is in the same directory.")
            st.stop()
    
    # Initialize Gemini 2.0 Flash client
    llm_client = genai.GenerativeModel(config.GEMINI_MODEL)
    
    # Create RAG system
    rag_system = RAGSystem(vector_store, llm_client)
    
    return rag_system

def display_chat_message(role, content, sources=None):
    """Display a chat message with proper styling."""
    # Escape HTML content to prevent rendering issues
    content = content.replace('<', '&lt;').replace('>', '&gt;')
    
    if role == "user":
        st.markdown(f"""
        <div class="chat-container">
            <div class="chat-message user-message">
                <strong>🙋 You:</strong><br>
                {content}
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="chat-container">
            <div class="chat-message assistant-message">
                <strong>🤖 RGIPT Assistant:</strong><br>
                {content}
            </div>
            {f'''<div class="source-info">
                <strong>📚 Sources:</strong> {', '.join(sources)}
            </div>''' if sources else ''}
        </div>
        """, unsafe_allow_html=True)

def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🎓 RGIPT Admission Assistant</h1>
        <p>Your AI-powered guide for RGIPT B.Tech Admissions 2025</p>
        <p><em>Powered by Google Gemini 2.0 Flash & Advanced RAG Technology</em></p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("📋 About")
        st.markdown("""
        This chatbot provides accurate information about RGIPT B.Tech admissions based on the official 2025 brochure.
        
        **Features:**
        - 🤖 AI-powered responses using Gemini
        - 📚 RAG technology for accurate answers
        - 🔍 Source attribution for transparency
        - 💬 Natural language queries
        """)
        
        st.header("💡 Sample Questions")
        sample_questions = config.SAMPLE_QUESTIONS
        
        for i, question in enumerate(sample_questions):
            if st.button(f"❓ {question[:35]}...", key=f"sample_{i}", help=question):
                st.session_state.current_question = question
        
        st.header("⚙️ Settings")
        num_results = st.slider("Number of context chunks to retrieve", 3, 10, config.DEFAULT_K)
        
        st.markdown("---")
        if st.button("🔄 Reset Chat", type="secondary"):
            st.session_state.messages = []
            st.rerun()
    
    # Initialize RAG system
    if 'rag_system' not in st.session_state:
        st.session_state.rag_system = initialize_rag_system()
    
    # Initialize chat history
    if 'messages' not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Hello! 👋 I'm your RGIPT admission assistant powered by Gemini 2.0 Flash. I can help you with comprehensive information about B.Tech admissions, including:\n\n• Eligibility criteria and requirements\n• Application process and important deadlines\n• Available programs and specializations\n• Fee structure and payment details\n• Hostel facilities and campus life\n• Placement records and career opportunities\n• Required documents and procedures\n\nWhat would you like to know about RGIPT admissions?",
                "sources": []
            }
        ]
    
    # Display chat history
    for message in st.session_state.messages:
        display_chat_message(
            message["role"], 
            message["content"], 
            message.get("sources", [])
        )
    
    # Handle sample question selection
    if 'current_question' in st.session_state:
        user_input = st.session_state.current_question
        del st.session_state.current_question
    else:
        # Chat input with enhanced visibility
        st.markdown("""
        <div style="margin: 2rem 0; padding: 1rem; background: linear-gradient(135deg, #e8f4f8 0%, #d1ecf1 100%); border-radius: 15px; border: 2px solid #17a2b8; text-align: center;">
            <h3 style="color: #0c5460; margin: 0;">💬 Ask Your Question Below</h3>
            <p style="color: #0c5460; margin: 0.5rem 0 0 0; font-size: 1rem;">Type your question about RGIPT admissions in the chat box below ↓</p>
        </div>
        """, unsafe_allow_html=True)
        
        user_input = st.chat_input("🎓 Ask me anything about RGIPT B.Tech admissions... (e.g., eligibility, fees, deadlines, programs)")
    
    if user_input:
        # Add user message to chat
        st.session_state.messages.append({
            "role": "user",
            "content": user_input,
            "sources": []
        })
        
        # Display user message
        display_chat_message("user", user_input)
        
        # Generate response
        with st.spinner("Searching through the admission brochure..."):
            try:
                # Query the RAG system
                response = st.session_state.rag_system.query(user_input, k=num_results)
                
                # Add assistant response to chat
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response['answer'],
                    "sources": response['sources']
                })
                
                # Display assistant response
                display_chat_message(
                    "assistant", 
                    response['answer'], 
                    response['sources']
                )
                
            except Exception as e:
                error_message = f"I apologize, but I encountered an error: {str(e)}"
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_message,
                    "sources": []
                })
                display_chat_message("assistant", error_message)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div class="footer">
        <p>🏛️ <strong>RGIPT Admission Assistant</strong> | Built with Streamlit, Google Gemini 2.0 Flash & Advanced RAG Technology</p>
        <p>⚠️ <em>This is an AI assistant. Please verify important information with official RGIPT sources.</em></p>
        <p>📧 For technical support or feedback, contact the development team.</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
