import streamlit as st
import os
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
import anthropic

# Load API key
load_dotenv()

# Page setup
st.set_page_config(page_title="Document Q&A Assistant", page_icon="📄")
st.title("📄 Document Q&A Assistant")
st.write("Upload a PDF and ask questions about it. Powered by RAG + Claude.")

# File uploader
uploaded_file = st.file_uploader("Upload a PDF document", type="pdf")

if uploaded_file is not None:
    # Read the PDF
    reader = PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text()

    # Clean: keep only lines with English letters
    lines = text.split("\n")
    english_lines = [ln for ln in lines if any("a" <= c.lower() <= "z" for c in ln)]
    text = "\n".join(english_lines)

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    chunks = splitter.split_text(text)

    # Build the vector database (cached so it runs once per file)
    @st.cache_resource
    def build_vectorstore(chunks_tuple):
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        return Chroma.from_texts(texts=list(chunks_tuple), embedding=embeddings)

    vectorstore = build_vectorstore(tuple(chunks))
    st.success(f"Document loaded and processed into {len(chunks)} chunks. Ask away!")

    # Question input
    question = st.text_input("Ask a question about the document:")

    if question:
        with st.spinner("Searching and thinking..."):
            # Retrieve relevant chunks
            results = vectorstore.similarity_search(question, k=2)
            context = "\n\n".join([doc.page_content for doc in results])

            # Ask Claude
            client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
            prompt = f"""Answer the question based only on the following context.
If the answer is not in the context, say "I could not find this in the document."

Context:
{context}

Question: {question}

Answer:"""
            message = client.messages.create(
                model="claude-sonnet-4-5",
                max_tokens=500,
                messages=[{"role": "user", "content": prompt}]
            )
            answer = message.content[0].text

        # Show the answer
        st.subheader("Answer")
        st.write(answer)

        # Show the sources (transparency)
        with st.expander("View source chunks used"):
            for i, doc in enumerate(results, 1):
                st.markdown(f"**Chunk {i}:**")
                st.text(doc.page_content)