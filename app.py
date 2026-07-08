from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
import os
from dotenv import load_dotenv
import anthropic

# قراءة ملف PDF
reader = PdfReader("documents/cv.pdf")

# استخراج النص من كل الصفحات
text = ""
for page in reader.pages:
    text += page.extract_text()
# Clean text: keep only lines with English letters (remove reversed Arabic)
#lines = text.split("\n")
#english_lines = []
#for line in lines:
    # keep the line if it contains at least one English letter
 #   if any("a" <= ch.lower() <= "z" for ch in line):
  #      english_lines.append(line)
#text = "\n".join(english_lines)
# طباعة النص لنتأكد أنه قُرئ
#print(text)
#print("---")
#print("Number of characters:", len(text))

# تقطيع النص إلى مقاطع صغيرة متداخلة
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)
chunks = splitter.split_text(text)

#print("Number of chunks:", len(chunks))
#print("--- First chunk ---")
#print(chunks[0])


# Convert each chunk into numbers (embeddings) that capture meaning
print("Creating embeddings... (first run downloads the model, please wait)")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Store the chunks and their embeddings in a vector database
vectorstore = Chroma.from_texts(texts=chunks, embedding=embeddings)

print("Vector database ready with", len(chunks), "chunks.")

# Test: search for the most relevant chunks to a question
question = "what most EDUCATION he earned?"
results = vectorstore.similarity_search(question, k=2)

#print("--- Question ---")
#print(question)
#print("--- Most relevant chunks ---")
#for i, doc in enumerate(results, 1):
 #   print(f"[Chunk {i}]")
  #  print(doc.page_content)
   # print()


    # Load the API key from the .env file
load_dotenv()
client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

# Combine the retrieved chunks into context
context = "\n\n".join([doc.page_content for doc in results])

# Ask Claude to answer using ONLY the retrieved context
prompt = f"""Answer the question based only on the following context from the document.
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

print("--- Claude's Answer ---")
print(message.content[0].text)