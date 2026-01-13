#!/usr/bin/env python3
"""
ONE-TIME INGESTION SCRIPT
Run this once to embed PDF and store vectors in ChromaDB
"""
import os
from dotenv import load_dotenv
import time

from langchain_community.document_loaders import PDFPlumberLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
import chromadb
from chromadb.utils import embedding_functions

# ==========================
# ENV SETUP
# ==========================

load_dotenv()

# ==========================
# CONFIG
# ==========================

PDF_PATH = r"c:\Users\Kushal\Desktop\Attendance_App\rag-service\document_store\pdfs\curriculum.pdf"
CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "curriculum_docs"

# ==========================
# EMBEDDINGS (HUGGING FACE)
# ==========================

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

# ==========================
# CHROMA DB SETUP
# ==========================

chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ==========================
# INGESTION FUNCTION
# ==========================

def ingest_pdf_to_chroma():
    """Ingest PDF document into ChromaDB - RUN ONLY ONCE"""
    print("🚀 Starting PDF ingestion process...")
    start_time = time.time()
    
    # 1. Load PDF
    print("📄 Loading PDF document...")
    loader = PDFPlumberLoader(PDF_PATH)
    documents = loader.load()
    print(f"✅ Loaded {len(documents)} pages from PDF")
    
    # 2. Split into chunks
    print("✂️ Splitting document into chunks...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = splitter.split_documents(documents)
    print(f"✅ Created {len(chunks)} chunks")
    
    # 3. Create or get collection
    print("📦 Setting up ChromaDB collection...")
    try:
        # Try to delete existing collection if it exists
        chroma_client.delete_collection(name=COLLECTION_NAME)
        print(f"🗑️ Deleted existing collection: {COLLECTION_NAME}")
    except:
        pass  # Collection doesn't exist, that's fine
    
    # Create new collection
    collection = chroma_client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_function
    )
    print(f"✅ Created new collection: {COLLECTION_NAME}")
    
    # 4. Add documents to collection
    print("💾 Adding documents to ChromaDB...")
    texts = [chunk.page_content for chunk in chunks]
    metadata = [chunk.metadata for chunk in chunks]
    ids = [f"chunk_{i}" for i in range(len(chunks))]
    
    collection.add(
        documents=texts,
        metadatas=metadata,
        ids=ids
    )
    print(f"✅ Added {len(chunks)} chunks to ChromaDB")
    
    end_time = time.time()
    print(f"🎉 Ingestion completed in {end_time - start_time:.2f} seconds")
    print(f"📂 Vectors stored in: {CHROMA_PATH}")
    print("\n✅ PDF ingestion complete! Now you can run the query script for fast responses.")

if __name__ == "__main__":
    ingest_pdf_to_chroma()