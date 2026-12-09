# 🧠 IntelliAssist AI
### Gemini-Powered AI Chatbot & Agent Platform

An intelligent AI-powered chatbot built with **Google Gemini**, featuring Retrieval-Augmented Generation (RAG), document-based question answering, semantic search, AI agents, and persistent conversation management.

IntelliAssist AI allows users to upload PDF and TXT documents, ask questions about their content, and receive context-aware AI-generated answers.

---

## 🚀 Key Features

### 📄 Document-Based RAG
- Upload PDF and TXT documents.
- Extract and process document content.
- Page-aware text chunking.
- Generate embeddings using Google's Gemini Embedding model.
- Retrieve relevant information using semantic and keyword-based search.
- Generate context-aware answers grounded in retrieved document content.

### 🤖 AI Agent Capabilities
- AI tool calling and execution.
- Calculator tool for mathematical operations.
- Dynamic skill loading.
- Agent and sub-agent workflows.
- Task management using todo functionality.
- Background task execution.

### 💬 Conversation Management
- Persistent chat history using SQLite.
- Create and manage multiple conversations.
- New Chat functionality.
- Delete conversations.
- Conversation isolation to prevent unintended context sharing.

### 🔐 Security & Reliability
- File upload validation.
- 10 MB upload size limit.
- SHA-256 file fingerprinting.
- Duplicate document detection.
- Prompt injection protection for uploaded documents.
- Environment-based API key management.

### 📊 Evaluation & Testing
- RAG retrieval evaluation.
- Precision, Recall, and F1-score metrics.
- Automated unit tests using Pytest.
- Debugging support for retrieved document chunks and relevance scores.

---

## 🏗️ RAG Architecture

IntelliAssist AI uses a Retrieval-Augmented Generation pipeline to answer questions using uploaded documents.

```text
       PDF / TXT Upload
              |
              v
       Document Extraction
              |
              v
         Text Chunking
              |
              v
      Gemini Embeddings
              |
              v
       Hybrid Retrieval
       (Semantic + Keyword)
              |
              v
       Relevant Chunks
              |
              v
       Gemini LLM
              |
              v
      Context-Aware Answer
```

### RAG Implementation Details

| Component | Implementation |
|---|---|
| Embedding Model | gemini-embedding-001 |
| LLM | Gemini API |
| Chunk Size | 500 words |
| Chunk Overlap | 50 words |
| Retrieval Strategy | Hybrid Search |
| Similarity Threshold | 0.60 |
| Retrieval Top-K | 8 |
| Persistence | SQLite |

---

## 🛠️ Technology Stack

**Programming Language**
- Python

**Generative AI**
- Google Gemini API
- Large Language Models (LLMs)
- Retrieval-Augmented Generation (RAG)
- Embeddings
- Semantic Search
- AI Agents
- Tool Calling

**Frameworks & Libraries**
- Streamlit
- Google Gen AI SDK
- Pytest

**Database**
- SQLite

**Security**
- SHA-256 Fingerprinting
- Input Validation
- Prompt Injection Protection

**Development Tools**
- Git
- GitHub
- Python Virtual Environment

---

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/alihassnboss705-cyber/IntelliAssist-AI.git
cd IntelliAssist-AI
```

### 2. Create a Virtual Environment

```bash
python3 -m venv venv
```

Activate it:

**macOS / Linux**
```bash
source venv/bin/activate
```

**Windows**
```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Gemini API Key

Create a `.env` file in the project root directory:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Keep your API key private. Never commit your `.env` file to GitHub.

### 5. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

---

## 🧪 Running Tests

Run the automated test suite:

```bash
python -m pytest -q
```

The project currently has **43 passing automated tests** covering database operations, RAG functionality, retrieval evaluation, and upload security.

---

## 📁 Project Structure

```text
IntelliAssist-AI/
│
├── app.py
├── database.py
├── rag_utils.py
├── upload_security.py
│
├── rag_evaluation.py
├── rag_cv_evaluation.py
├── rag_evaluation_dataset.py
│
├── tests/
│   ├── test_database.py
│   ├── test_rag.py
│   ├── test_rag_evaluation.py
│   └── test_upload_security.py
│
├── .gitignore
└── README.md
```

---

## 🎯 Project Goals

- Build practical Generative AI applications.
- Implement document-grounded question answering using RAG.
- Explore AI agent workflows and tool execution.
- Improve retrieval quality through evaluation metrics.
- Build secure and reliable AI-powered applications.

---

## 👨‍💻 Developer

**Ali Hassan**  
AI Engineer

- **GitHub:** https://github.com/alihassnboss705-cyber
- **LinkedIn:** https://linkedin.com/in/ali-hassan
- **Email:** alihassnboss705@gmail.com

---

⭐ If you find this project interesting, consider giving it a star!