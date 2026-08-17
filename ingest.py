"""
ingest.py
---------
Builds the Chroma vector store from documents in ./data.

Chroma is an embedded vector database (SQLite-backed under the hood).
Unlike FAISS, it persists automatically as you add documents — there's
no separate save_local()/load_local() step, it just writes to
`persist_directory` as it goes.

Usage:
    python ingest.py               # loads ./data, persists to ./chroma_db
    python ingest.py ./my_folder   # loads a custom folder
"""

import sys
import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

from loaders import load_documents

PERSIST_DIR = "./chroma_db"
COLLECTION_NAME = "rag_documents"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def build_index(data_folder: str = "./data", persist_dir: str = PERSIST_DIR):
    print(f"[ingest] loading documents from {data_folder} ...")
    docs = load_documents(data_folder)
    print(f"[ingest] loaded {len(docs)} raw document(s)/page(s)")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    print(f"[ingest] split into {len(chunks)} chunks")

    print(f"[ingest] embedding with {EMBEDDING_MODEL} (runs locally, first call downloads the model)...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    # Chroma persists to disk automatically as documents are added —
    # no separate save step needed, unlike FAISS's save_local().
    #
    # If you re-run ingest.py, we start from a clean collection each
    # time so you don't end up with duplicate chunks from old runs.
    if os.path.isdir(persist_dir):
        import shutil
        shutil.rmtree(persist_dir)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=persist_dir,
    )
    print(f"[ingest] persisted Chroma collection '{COLLECTION_NAME}' to {persist_dir}")
    return vectorstore


def load_index(persist_dir: str = PERSIST_DIR):
    """Load a previously-built Chroma collection instead of re-embedding everything."""
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=persist_dir,
    )


if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else "./data"
    build_index(folder)
