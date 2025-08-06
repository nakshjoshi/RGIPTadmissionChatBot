# 🚀 Quick Start Guide - RGIPT Admission Chatbot

## Prerequisites
- Python 3.8 or higher
- Google Gemini API key (get it from [Google AI Studio](https://makersuite.google.com/app/apikey))
- PDF file: "Brochure_Btech_Admission 2025.pdf" in the same directory

## 1. Setup Environment

### Option A: Automatic Setup (Windows)
```bash
# Double-click the batch file
run_chatbot.bat
```

### Option B: Manual Setup
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## 2. Configure API Key

Create a `.env` file in the project directory:
```
GEMINI_API_KEY=your_actual_gemini_api_key_here
```

## 3. Run Initial Setup

```bash
python setup.py
```

This will:
- ✅ Check all dependencies
- ✅ Validate API key
- ✅ Process the PDF document
- ✅ Create vector embeddings
- ✅ Test the complete system

## 4. Launch the Chatbot

```bash
streamlit run app.py
```

The chatbot will open in your web browser at `http://localhost:8501`

## 5. Test the System (Optional)

```bash
python test_system.py
```

## 🎯 Features

### Advanced RAG Implementation
- **Smart Chunking**: 1000 tokens per chunk with 200 token overlap
- **Semantic Search**: Using SentenceTransformers embeddings
- **FAISS Vector Store**: Fast similarity search
- **Context Optimization**: Intelligent context selection

### Optimized for RGIPT Queries
- **Domain-Specific Prompts**: Tailored for admission queries
- **Source Attribution**: Shows page references
- **Comprehensive Coverage**: Eligibility, fees, deadlines, facilities

### Professional UI
- **Clean Design**: Modern Streamlit interface
- **Sample Questions**: Quick-start queries
- **Chat History**: Persistent conversation
- **Mobile Responsive**: Works on all devices

## 📝 Sample Questions to Try

1. "What are the eligibility criteria for B.Tech admission?"
2. "What is the application process and important deadlines?"
3. "What B.Tech programs are available at RGIPT?"
4. "What are the fees for different programs?"
5. "What documents are required for admission?"
6. "What are the hostel and accommodation facilities?"
7. "How is the placement record of RGIPT?"
8. "What scholarships are available?"

## 🔧 Troubleshooting

### Common Issues

**1. "No module named 'xyz'"**
```bash
pip install -r requirements.txt
```

**2. "API key not configured"**
- Check your `.env` file
- Ensure GEMINI_API_KEY is set correctly
- Verify the API key works at [Google AI Studio](https://makersuite.google.com/)

**3. "PDF file not found"**
- Ensure "Brochure_Btech_Admission 2025.pdf" is in the project directory
- Check the file name matches exactly

**4. "Vector store creation failed"**
- Check available disk space
- Ensure write permissions in the directory
- Try deleting the "vector_store" folder and running setup again

**5. "Streamlit port already in use"**
```bash
streamlit run app.py --server.port 8502
```

### Performance Optimization

**For faster loading:**
- The vector store is created once and reused
- First run takes 2-3 minutes to process the PDF
- Subsequent runs load instantly

**For better responses:**
- Adjust the number of context chunks in the sidebar (3-10)
- More chunks = more context but slower responses
- Fewer chunks = faster but potentially less comprehensive

## 📊 System Architecture

```
User Query → Streamlit Frontend → RAG System → Vector Search → Context Retrieval → Gemini API → Response Generation → UI Display
```

## 🔒 Privacy & Security

- All processing is done locally except for Gemini API calls
- No user data is stored permanently
- API key is kept secure in environment variables
- PDF content is processed locally

## 📈 Advanced Configuration

Edit `config.py` to customize:
- Chunk size and overlap
- Number of retrieval results
- Similarity thresholds
- Model parameters

## 🆘 Support

If you encounter issues:
1. Run `python test_system.py` to diagnose problems
2. Check the console output for detailed error messages
3. Ensure all prerequisites are met
4. Verify the PDF file is complete and readable

---

**Ready to start? Run the setup and launch your RGIPT admission assistant! 🎓**
