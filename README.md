

# RAG Agent Assistant

An AI-powered document question-answering application built using Python, Streamlit, Retrieval-Augmented Generation (RAG), and Groq LLMs.

This application allows users to upload documents, retrieve relevant information, and ask questions in natural language. It generates answers using the uploaded document content and provides relevant source references.

## 🚀 Project Overview

The RAG Agent Assistant combines document retrieval with Large Language Models (LLMs) to provide context-aware answers.

Instead of relying only on the model's pre-trained knowledge, the application retrieves relevant information from documents and uses that context to generate responses.

## ✨ Features

- **Document Processing:** Load and process PDF and TXT documents.
- **Document Question Answering:** Ask questions based on document content.
- **RAG Pipeline:** Retrieve relevant document chunks before generating answers.
- **Semantic Search:** Find relevant information using text embeddings.
- **Vector Search:** Uses FAISS for similarity search, with a NumPy fallback.
- **AI-Powered Responses:** Uses Groq LLM integration.
- **Source References:** Provides relevant document sources for answers.
- **Streamlit Interface:** Simple and interactive web application.
- **Sample Documents:** Includes sample PDF documents for testing.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Backend development |
| Streamlit | Web application interface |
| Groq API | LLM-powered responses |
| Sentence Transformers | Text embeddings |
| FAISS | Vector similarity search |
| NumPy | Numerical operations |
| PyPDF | PDF document processing |
| Python-dotenv | Environment variable management |

## 📂 Project Structure

```text
rag-agent-assistant/
│
├── app/
│   ├── __init__.py
│   ├── agent.py
│   ├── config.py
│   ├── logging_utils.py
│   ├── main.py
│   ├── rag.py
│   └── tools.py
│
├── data/
│   └── sample_docs/
│       ├── SQL_Joins_Detailed_Interview_Handbook.pdf
│       └── introduction_to_ai_engineering.pdf
│
├── eval/
│   ├── __init__.py
│   ├── eval_set.json
│   └── evaluate.py
│
├── tests/
│   ├── __init__.py
│   ├── conftest.py
│   ├── test_agent.py
│   ├── test_rag.py
│   └── test_tools.py
│
├── .env.example
├── .gitignore
├── Dockerfile
├── requirements.txt
├── streamlit_app.py
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/gawadeomkar0516/rag-agent-assistant.git
```

### 2. Navigate to the Project Directory

```bash
cd rag-agent-assistant
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure Environment Variables

Create a `.env` file in the project root and add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key
```

Get your API key from [Groq Console](https://console.groq.com/).

**Important:** Never upload your actual `.env` file or API key to GitHub.

### 6. Run the Application

```bash
python -m streamlit run streamlit_app.py
```

The application will open in your browser, usually at:

```text
http://localhost:8501
```

## 🔄 How It Works

1. The user uploads a PDF or TXT document.
2. The application extracts text from the document.
3. The extracted text is divided into smaller chunks.
4. Sentence Transformers generates embeddings for the chunks.
5. FAISS performs similarity search to retrieve relevant chunks.
6. The retrieved context is passed to the Groq-powered AI agent.
7. The AI generates an answer based on the retrieved information.
8. Relevant source references are provided with the response.

## 📄 Sample Documents

The repository includes sample documents for testing:

- SQL Joins Detailed Interview Handbook
- Introduction to AI Engineering

You can use these documents to test document-based question answering.

## 🧪 Testing

Run the test suite using:

```bash
pytest
```

## 🎯 Use Cases

- Studying and understanding PDF documents.
- Asking questions about technical documentation.
- Searching information in study materials.
- Understanding interview preparation documents.
- Retrieving information from uploaded text files.

## 🔮 Future Enhancements

- Support for additional document formats such as DOCX.
- Chat history and conversation memory.
- Multiple document collections.
- Improved document retrieval and ranking.
- User authentication.
- Cloud deployment.
- Enhanced response evaluation.

## 👨‍💻 Author

**Omkar Gawade**

GitHub: [@gawadeomkar0516](https://github.com/gawadeomkar0516)

---

⭐ If you find this project useful, consider starring the repository!

