import streamlit as st
import time
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain_community.llms import Ollama
from langchain_community.embeddings import OllamaEmbeddings

st.set_page_config(page_title="AI Document Intelligence System", layout="wide")

# ---------------- SIDEBAR ---------------- #
st.sidebar.title("⚙️ Settings")

model_option = st.sidebar.selectbox(
    "Select LLM Model",
    ["phi3", "mistral"]
)

chunk_size = st.sidebar.slider("Chunk Size", 300, 1000, 500)
top_k = st.sidebar.slider("Top K Retrieval", 1, 6, 3)

st.sidebar.markdown("---")
st.sidebar.success("System Status: Ready")
st.sidebar.info("Built with LangChain + FAISS + Ollama")

# ---------------- MAIN HEADER ---------------- #
st.markdown("""
# 📄 AI Document Intelligence Platform
### Enterprise-Grade Retrieval-Augmented Generation (RAG)
""")

st.divider()

st.markdown("""
**Key Capabilities:**
- Semantic Search  
- Context-Aware Q&A  
- Adjustable Retrieval Depth  
- Fully Offline AI Inference  
""")

st.divider()
with st.expander("ℹ️ How This System Works"):
    st.markdown("""
    - PDF is parsed and chunked  
    - Text converted to vector embeddings  
    - FAISS builds semantic index  
    - Top relevant chunks retrieved  
    - Local LLM generates contextual answer  
    """)

uploaded_file = st.file_uploader("Upload a PDF Document", type="pdf")


# ---------------- PDF PROCESSING FUNCTION ---------------- #
@st.cache_resource
def process_pdf(file_path, chunk_size):
    loader = PyPDFLoader(file_path)
    documents = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=50
    )

    docs = text_splitter.split_documents(documents)

    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    vectorstore = FAISS.from_documents(docs, embeddings)

    return vectorstore.as_retriever()


# ---------------- MAIN LOGIC ---------------- #
if uploaded_file:
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.read())

    st.success("Document uploaded successfully.")

    retriever = process_pdf("temp.pdf", chunk_size)
    retriever.search_kwargs["k"] = top_k

    llm = Ollama(model=model_option, temperature=0)

    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever
    )

    st.divider()

    question = st.text_input("🔍 Ask a question about your document")

    if question:
        with st.spinner("Analyzing document..."):
            start_time = time.time()
            answer = qa.run(question)
            end_time = time.time()

        st.markdown("## 📌 AI Response")

        st.markdown(
            f"""
            <div style="background-color:#1e293b;padding:20px;border-radius:10px;">
            {answer}
            </div>
            """,
            unsafe_allow_html=True
        )

        st.caption(f"Response time: {round(end_time - start_time, 2)} seconds")


# ---------------- FOOTER ---------------- #
st.divider()
st.markdown(
    "<center>🚀 Developed as an AI/ML Portfolio Project | Local RAG Architecture</center>",
    unsafe_allow_html=True
)