# AI-Powered PDF Question Answering Chatbot (RAG)

An AI-powered chatbot that allows users to upload PDF documents and ask questions about their content. It uses Retrieval-Augmented Generation (RAG) to retrieve relevant text passages and generate answers using an LLM.

## Features

- Upload and process PDF documents.
- Extract text while preserving PDF page numbers.
- Split documents into smaller text chunks.
- Generate embeddings using Sentence Transformers.
- Store and retrieve document embeddings using FAISS.
- Ask questions in natural language.
- Generate answers using the Groq API.
- Display retrieved PDF pages and source passages.

## Tech Stack

- **Python** – Programming language
- **Streamlit** – Web interface
- **LangChain** – RAG application framework
- **FAISS** – Vector database
- **Hugging Face Sentence Transformers** – Text embeddings
- **Groq API** – LLM inference
- **PyPDF** – PDF text extraction

## Project Workflow

1. Upload a PDF document.
2. Extract text from each page.
3. Split the text into chunks.
4. Generate embeddings for the chunks.
5. Store embeddings in FAISS.
6. Retrieve relevant passages based on the user's question.
7. Generate an answer using Groq.
8. Display the answer and retrieved source pages.

## Installation

Clone the repository:

```bash
git clone https://github.com/kasi8118/-AI-PDF-Question-Answering-Chatbot.git
cd -AI-PDF-Question-Answering-Chatbot
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Set your Groq API key as an environment variable:

```bash
export GROQ_API_KEY="your_groq_api_key"
```

On Windows PowerShell:

```powershell
$env:GROQ_API_KEY="your_groq_api_key"
```

Run the application:

```bash
streamlit run app.py
```

## Project Structure

```text
AI-PDF-Question-Answering-Chatbot/
│
├── app.py
├── requirements.txt
└── README.md
```

## Learning Outcomes

- Understanding Retrieval-Augmented Generation (RAG).
- Working with vector databases and embeddings.
- Building applications using LangChain.
- Integrating an LLM through an API.
- Developing interactive applications using Streamlit.

## Future Improvements

- Improve retrieval accuracy.
- Add conversation history.
- Support multiple PDF documents.
- Improve source citation accuracy.

## Author

**B. Maha Kasi Reddy**

GitHub: https://github.com/kasi8118

LinkedIn: https://www.linkedin.com/in/bysani-maha-kasi-reddy-03631b368/
