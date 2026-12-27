import streamlit as st
import os
import io

from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq

st.set_page_config(
    page_title="AI PDF Chatbot",
    page_icon="📚",
    layout="centered"
)

st.title("📚 AI-Powered PDF Chatbot")
st.write("Upload a PDF, ask questions, and get answers with page references.")

uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)

if uploaded_file is not None:
    st.success(f"Selected: {uploaded_file.name}")

    if st.button("Process PDF"):
        with st.spinner("Reading and processing your PDF..."):
            reader = PdfReader(io.BytesIO(uploaded_file.getvalue()))
            page_documents = []

            for page_number, page in enumerate(reader.pages, start=1):
                page_text = page.extract_text()
                if page_text and page_text.strip():
                    page_documents.append(
                        Document(
                            page_content=page_text,
                            metadata={"page": page_number}
                        )
                    )

            if not page_documents:
                st.error("No readable text found in this PDF.")
            else:
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1000,
                    chunk_overlap=200
                )
                chunks = splitter.split_documents(page_documents)
                embeddings = HuggingFaceEmbeddings(
                    model_name="sentence-transformers/all-MiniLM-L6-v2"
                )
                st.session_state.vectorstore = FAISS.from_documents(
                    chunks,
                    embedding=embeddings
                )
                st.session_state.file_name = uploaded_file.name
                st.success(f"PDF processed! {len(page_documents)} pages and {len(chunks)} text chunks indexed.")

if "vectorstore" in st.session_state:
    st.divider()
    st.subheader("Ask your PDF")

    question = st.text_input("Enter your question:")

    if st.button("Get Answer") and question.strip():
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            st.error("Groq API key is not available. Please restore it in Colab.")
        else:
            with st.spinner("Finding information and generating your answer..."):
                docs = st.session_state.vectorstore.similarity_search(
                    question,
                    k=8
                )

                context = "\n\n".join(
                    f"[PDF Page {doc.metadata['page']}]\n{doc.page_content}"
                    for doc in docs
                )

                prompt = f"""
You are an intelligent PDF question-answering assistant.

Answer the user's question using the relevant information
in the provided PDF passages.

Instructions:
1. Read all passages carefully.
2. Give a clear and simple answer.
3. Use only information supported by the passages.
4. You may summarize the information in your own words.
5. Cite the PDF page number for information you use.
6. Do not invent page numbers or facts.
7. If the answer is not available, say:
"I could not find this information in the PDF."

PDF CONTENT:
{context}

USER QUESTION:
{question}

ANSWER:
"""
                llm = ChatGroq(
                    model="openai/gpt-oss-120b",
                    temperature=0,
                    api_key=api_key
                )
                response = llm.invoke(prompt)

                st.subheader("🤖 Chatbot Answer")
                st.markdown(response.content)

                pages = sorted(set(doc.metadata["page"] for doc in docs))
                st.subheader("📄 Retrieved PDF Pages")
                st.write(", ".join(str(page) for page in pages))

                with st.expander("View retrieved source passages"):
                    for i, doc in enumerate(docs, 1):
                        st.markdown(f"**Source {i} — PDF Page {doc.metadata['page']}**")
                        st.write(doc.page_content)
                        st.divider()
