from dotenv import load_dotenv

from langchain_groq import ChatGroq

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

load_dotenv()

# ===================================
# STEP 1: LOAD PDF
# ===================================

loader = PyPDFLoader("data/docker.pdf")

documents = loader.load()

print(f"Loaded {len(documents)} pages")

# ===================================
# STEP 2: SPLIT DOCUMENTS
# ===================================

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(documents)

print(f"Created {len(chunks)} chunks")

# ===================================
# STEP 3: EMBEDDINGS
# ===================================

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ===================================
# STEP 4: CREATE VECTOR STORE
# ===================================

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db"
)

print("Vector Database Ready")

# ===================================
# STEP 5: RETRIEVER
# ===================================

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)

# ===================================
# STEP 6: GROQ LLM
# ===================================

llm = ChatGroq(
    model="llama-3.3-70b-versatile"
)

# ===================================
# STEP 7: CHAT LOOP
# ===================================

print("\nChat With PDF Started")
print("Type 'exit' to quit\n")

while True:

    question = input("Ask: ")

    if question.lower() == "exit":
        break

    # -------------------------
    # Retrieve Relevant Chunks
    # -------------------------

    retrieved_docs = retriever.invoke(
        question
    )

    # -------------------------
    # Build Context
    # -------------------------

    context = "\n\n".join(
        doc.page_content
        for doc in retrieved_docs
    )

    # -------------------------
    # Prompt
    # -------------------------

    prompt = f"""
You are a helpful PDF assistant.

Answer ONLY from the provided context.

If the answer is not available in the context,
say:

"I could not find that information in the PDF."

Context:
{context}

Question:
{question}
"""

    # -------------------------
    # LLM Response
    # -------------------------

    response = llm.invoke(
        prompt
    )

    print("\nAnswer:")
    print(response.content)
    print()