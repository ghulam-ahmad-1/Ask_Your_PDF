import streamlit as st
from langchain.text_splitter import RecursiveCharacterTextSplitter
import PyPDF2
import google.generativeai as genai
import os
import base64
import chromadb
from sentence_transformers import SentenceTransformer
import pandas as pd

# Configure Gemini API
GEMINI_API_KEY = "your-gemini-api-key-here"  # Replace with your actual Gemini API key
if not GEMINI_API_KEY:
    st.error("Gemini API key not found. Please set it in the code or environment variables.")
    st.stop()
genai.configure(api_key=GEMINI_API_KEY)

# Initialize Gemini model
model = genai.GenerativeModel('gemini-1.5-flash')

# Initialize Chroma DB and SentenceTransformer
chroma_client = chromadb.Client()
embedder = SentenceTransformer('all-MiniLM-L6-v2')

# PDF preprocessing
def file_preprocessing(file_path):
    pdf_reader = PyPDF2.PdfReader(file_path)
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text() or ""
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=10000, chunk_overlap=1000)
    texts = text_splitter.split_text(text)
    return texts

# Store text chunks in Chroma DB
def store_in_chroma(text_chunks, collection_name="pdf_chunks"):
    try:
        chroma_client.delete_collection(collection_name)
    except:
        pass
    collection = chroma_client.create_collection(collection_name)
    embeddings = embedder.encode(text_chunks, show_progress_bar=False)
    collection.add(
        documents=text_chunks,
        embeddings=embeddings,
        ids=[f"chunk_{i}" for i in range(len(text_chunks))]
    )
    return collection

# Retrieve relevant chunks from Chroma
def retrieve_relevant_chunks(query, collection, n_results=3):
    query_embedding = embedder.encode([query])[0]
    results = collection.query(query_embeddings=[query_embedding], n_results=n_results)
    return results['documents'][0]

# Answer questions using Gemini
def answer_question(question, collection):
    relevant_chunks = retrieve_relevant_chunks(question, collection)
    prompt = (
        f"Based on the following text, answer the question: '{question}'\n\n"
        f"Text:\n{' '.join(relevant_chunks)}\n\n"
        "Provide a concise and accurate answer."
    )
    try:
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"Error: {str(e)}"

# Display PDF in app
# @st.cache_data
# def displayPDF(file):
#     with open(file, "rb") as f:
#         base64_pdf = base64.b64encode(f.read()).decode('utf-8')
#     pdf_display = f'<iframe src="data:application/pdf;base64,{base64_pdf}" width="100%" height="600" type="application/pdf"></iframe>'
#     st.markdown(pdf_display, unsafe_allow_html=True)
@st.cache_data
def displayPDF(file):
    with open(file, "rb") as f:
        base64_pdf = base64.b64encode(f.read()).decode('utf-8')
    pdf_display = f'<iframe src="data:application/pdf;base64,{base64_pdf}" width="100%" height="600" type="application/pdf"></iframe>'
    st.markdown(pdf_display, unsafe_allow_html=True)

# Set app layout and branding
st.set_page_config(page_title="AskYourPDF", layout="wide")

def main():
    st.title("📄 AskYourPDF: AI-Powered Document Conversations")
    st.markdown("Upload a PDF and ask questions. Get answers instantly powered by Gemini & ChromaDB.")

    with st.sidebar:
        st.image("C:\\Users\\ghula\\Downloads\\google-gemini-icon.svg", use_container_width=True)
        st.markdown("#### Powered by:")
        st.markdown("- Google Gemini 1.5 Flash\n- Chroma Vector DB\n- Sentence Transformers")
        st.markdown("---")
        st.info("This app allows document-level Q&A. For summaries, just type: `Summarize the document` in the question box!")

    uploaded_file = st.file_uploader("📤 Upload your PDF file", type=['pdf'])

    if uploaded_file is not None:
        # Save uploaded file
        if not os.path.exists("Data"):
            os.makedirs("Data")
        filepath = os.path.join("Data", uploaded_file.name)
        with open(filepath, "wb") as temp_file:
            temp_file.write(uploaded_file.read())
        st.success(f"File '{uploaded_file.name}' uploaded successfully.")
        # Preprocess and store in Chroma
        with st.spinner("🔍 Processing document..."):
            text_chunks = file_preprocessing(filepath)
            collection = store_in_chroma(text_chunks)
        word_count = sum(len(chunk.split()) for chunk in text_chunks)
        st.info(f"📝 Document processed with ~{word_count} words.")

        # Q&A Section
        st.markdown("### ❓ Ask a Question About the Document")
        question = st.text_input("Type your question below (e.g., 'What is the conclusion?' or 'Summarize the document'):")

        if st.button("💬 Get Answer"):
            if question.strip() == "":
                st.warning("⚠️ Please enter a question.")
            else:
                with st.spinner("Generating response..."):
                    answer = answer_question(question, collection)
                st.success("✅ Answer Retrieved")
                st.write(answer)

if __name__ == "__main__":
    main()
