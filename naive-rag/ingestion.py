import os
import certifi
from pathlib import Path
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_mongodb import MongoDBAtlasVectorSearch
from pymongo import MongoClient

load_dotenv()

from constants import (
    MONGO_DB_URL,
    DB_NAME,
    COLLECTION_NAME,
    INDEX_NAME,
    OPENAI_API_KEY,
)
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


def collect_pdf_paths(docs_dir: str) -> list[Path]:
    """Return a sorted list of paths to all PDF files in the given directory."""
    docs_path = Path(docs_dir)
    pdf_paths = sorted(docs_path.glob("*.pdf"))
    print(f"Found {len(pdf_paths)} PDF files")
    return pdf_paths


def load_and_chunk_pdfs(pdf_paths: list[Path]) -> list:
    """
    Load each PDF, attach source_file metadata to every page, and split
    into overlapping chunks using the configured chunk size and overlap.
    """
    all_chunks = []
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
    )

    for pdf_path in pdf_paths:
        print(f"Processing: {pdf_path.name}")
        try:
            loader = PyPDFLoader(str(pdf_path))
            raw_documents = loader.load()
            for doc in raw_documents:
                doc.metadata["source_file"] = pdf_path.name
            chunks = text_splitter.split_documents(raw_documents)
            all_chunks.extend(chunks)
            print(f"  -> Created {len(chunks)} chunks")
        except Exception as e:
            print(f"  -> Error processing {pdf_path.name}: {e}")

    print(f"\nTotal chunks created: {len(all_chunks)}")
    return all_chunks


def _ensure_collection_ready():
    """
    Connect to MongoDB and prepare the collection for ingestion.
    Creates the collection if it does not exist; otherwise clears existing documents.
    Returns (mongo_client, collection).
    """
    client = MongoClient(MONGO_DB_URL, tlsCAFile=certifi.where())
    db = client[DB_NAME]
    if COLLECTION_NAME not in db.list_collection_names():
        db.create_collection(COLLECTION_NAME)
        print(f"Created collection: {COLLECTION_NAME}")
    else:
        db[COLLECTION_NAME].delete_many({})
        print(f"Cleared existing documents in: {COLLECTION_NAME}")
    return client, db[COLLECTION_NAME]


def _embed_and_upsert(collection, documents: list):
    """
    Compute embeddings for the documents and store them in the collection
    using MongoDB Atlas Vector Search (creates/updates the vector index).
    """
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=OPENAI_API_KEY,
    )
    print("\nCreating embeddings and storing in MongoDB...")
    MongoDBAtlasVectorSearch.from_documents(
        documents=documents,
        embedding=embeddings,
        collection=collection,
        index_name=INDEX_NAME,
    )
    print(f"Successfully stored {len(documents)} document chunks in MongoDB")


def main():
    """
    Run the full ingestion pipeline: discover PDFs in docs/, chunk them,
    then compute embeddings and store in MongoDB Atlas Vector Search.
    """
    print("=" * 50)
    print("Naive RAG - Ingestion Pipeline")
    print("=" * 50)

    if not MONGO_DB_URL:
        raise ValueError("MONGO_DB_URL environment variable not set")
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY environment variable not set")

    script_dir = Path(__file__).parent
    docs_dir = script_dir.parent / "docs"
    if not docs_dir.exists():
        raise FileNotFoundError(f"Docs directory not found: {docs_dir}")

    pdf_paths = collect_pdf_paths(docs_dir)
    if not pdf_paths:
        raise ValueError("No PDF files found in docs directory")

    documents = load_and_chunk_pdfs(pdf_paths)
    client, collection = _ensure_collection_ready()

    try:
        _embed_and_upsert(collection, documents)
        print("\n✅ Ingestion complete!")
        print(f"   Database: {DB_NAME}")
        print(f"   Collection: {COLLECTION_NAME}")
        print(f"   Documents stored: {len(documents)}")
    finally:
        client.close()


if __name__ == "__main__":
    main()
