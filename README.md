# 🎓 RVITM Information Assistant – RAG-Based College Chatbot

An AI-powered conversational assistant that provides information about **RV Institute of Technology and Management (RVITM), Bengaluru**, using Retrieval-Augmented Generation (RAG).

The application allows users to ask questions about the institution, academic programmes, admissions, placements, campus life and other college-related information. It retrieves relevant information from a structured PDF knowledge base and uses a Large Language Model (LLM) to generate context-aware responses.

## 🚀 Project Overview

Traditional chatbots often rely entirely on the pre-trained knowledge of language models, which can result in inaccurate or outdated responses.

This project implements a **Retrieval-Augmented Generation (RAG)** approach, where relevant information is retrieved from a college-specific knowledge base before being passed to an LLM for answer generation.

The objective is to provide users with a simple, interactive and document-grounded platform for accessing RVITM information.

## ✨ Key Features

- **Conversational Interface:** Interactive chatbot built using Streamlit.
- **PDF-Based Knowledge Base:** Extracts college information from a structured PDF document.
- **Text Chunking:** Divides extracted content into smaller, overlapping text segments.
- **Semantic Search:** Uses Sentence Transformers to generate embeddings and identify relevant information.
- **Similarity-Based Retrieval:** Retrieves the most relevant text chunks using cosine similarity.
- **LLM Integration:** Uses Groq API for generating natural-language responses.
- **Source Transparency:** Displays retrieved PDF passages along with page numbers and similarity scores.
- **Configurable Retrieval:** Allows users to adjust the number of retrieved chunks (Top-K).
- **Unit Testing:** Includes tests for document extraction, chunking, semantic retrieval and answer generation.

## 🧠 RAG Architecture

The application follows three fundamental stages of Retrieval-Augmented Generation:

### 1. Retrieval
- Extract text from the RVITM knowledge-base PDF using PyPDF.
- Divide the extracted content into chunks of 900 characters with an overlap of 120 characters.
- Generate dense semantic embeddings using the `all-MiniLM-L6-v2` model.
- Convert the user query into an embedding.
- Calculate cosine similarity to retrieve the most relevant chunks.

### 2. Augmentation
- Combine the user's query with the retrieved PDF passages.
- Construct a context-aware prompt containing the relevant information.
- Instruct the language model to answer using only the supplied source passages.

### 3. Generation
- Send the augmented prompt to the Groq API.
- Generate a natural-language response using the configured LLM.
- Display the answer through the Streamlit interface, along with the retrieved source passages.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core application development |
| Streamlit | Interactive chatbot interface |
| FastEmbed | Generating semantic embeddings |
| Sentence Transformers | `all-MiniLM-L6-v2` embedding model |
| NumPy | Vector operations and cosine similarity |
| PyPDF | Extracting text from PDF documents |
| Groq API | LLM-based answer generation |
| Python Unittest | Automated testing |

## 📂 Project Structure

```text
RVITM-RAG-Assistant/
│
├── app.py
│   └── Streamlit frontend and chat interface
│
├── rvitm_rag.py
│   └── Core RAG pipeline
│
├── RVITM_College_Info_RAG.pdf
│   └── RVITM college information knowledge base
│
├── test_rvitm_rag.py
│   └── Unit tests for RAG components
│
├── requirements.txt
│   └── Project dependencies
│
├── .env
│   └── Groq API key (not committed to GitHub)
│
└── README.md
    └── Project documentation
```

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.10 or later
- pip package manager
- Groq API key

### Step 1: Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
```

Navigate to the project directory:

```bash
cd RVITM-RAG-Assistant
```

### Step 2: Create a Virtual Environment (Recommended)

```bash
python -m venv venv
```

Activate the environment:

**Windows:**
```bash
venv\Scripts\activate
```

**macOS / Linux:**
```bash
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Configure Groq API Key

Create a `.env` file in the root directory:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Obtain an API key from [Groq Console](https://console.groq.com/).

Alternatively, the application allows users to enter their API key through the Streamlit sidebar.

### Step 5: Run the Application

```bash
streamlit run app.py
```

The application will open in your default browser.

## 🧪 Running Tests

The project includes unit tests to verify the functionality of its core components.

Run the test suite using:

```bash
python -m unittest test_rvitm_rag.py
```

The tests cover:

- Text chunking and overlap validation.
- PDF text extraction and chunk generation.
- Semantic retrieval using paraphrased queries.
- Embedding dimension verification.
- LLM answer generation using mocked Groq API responses.

## 📚 Knowledge Base

The application uses `RVITM_College_Info_RAG.pdf` as its primary information source.

The document includes:

- Institution overview and contact information.
- Undergraduate and postgraduate programmes.
- Admission procedures and quotas.
- Infrastructure and institutional strengths.
- Placement information and recruiters.
- Campus life, clubs and activities.
- Research and innovation.
- Alumni network.
- Frequently asked questions.

**Note:** Responses are limited to the information available in the supplied knowledge base. Information not covered in the document may not be available through the assistant.

## 🔮 Future Enhancements

- Integration with vector databases such as FAISS or ChromaDB.
- Support for multiple PDF documents and knowledge sources.
- Persistent vector storage to avoid regenerating embeddings.
- Improved retrieval using hybrid search and reranking.
- Conversation memory for multi-turn interactions.
- Document upload functionality.
- Deployment as a publicly accessible web application.

## 👨‍💻 Author

**Vansh**

Computer Science Engineering Student

---

*Built to explore Retrieval-Augmented Generation, semantic search and practical applications of Large Language Models.*
