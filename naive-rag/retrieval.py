import os
import certifi
from dotenv import load_dotenv

from langchain_openai import OpenAIEmbeddings
from langchain_mongodb import MongoDBAtlasVectorSearch
from pymongo import MongoClient

load_dotenv()

from constants import (
    OPENAI_API_KEY,
    MONGO_DB_URL,
    DB_NAME,
    COLLECTION_NAME,
    INDEX_NAME,
    DEFAULT_TOP_K,
)


def _connect_vector_store():
    """
    Connect to MongoDB and build the vector store used for similarity search.
    Returns (vector_store, mongo_client). Caller must close the client when done.
    """
    mongo_client = MongoClient(MONGO_DB_URL, tlsCAFile=certifi.where())
    collection = mongo_client[DB_NAME][COLLECTION_NAME]
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=OPENAI_API_KEY,
    )
    vector_store = MongoDBAtlasVectorSearch(
        collection=collection,
        embedding=embeddings,
        index_name=INDEX_NAME,
    )
    return vector_store, mongo_client


def retrieve_documents(query: str, top_k: int = DEFAULT_TOP_K) -> list:
    """
    Retrieve the most similar document chunks for a query from the vector store.
    Returns a list of document objects with metadata (source_file, page, etc.).
    """
    vector_store, mongo_client = _connect_vector_store()
    try:
        retrieved_docs = vector_store.similarity_search(query=query, k=top_k)
        return retrieved_docs
    finally:
        mongo_client.close()


def retrieve_documents_with_scores(query: str, top_k: int = DEFAULT_TOP_K) -> list:
    """
    Same as retrieve_documents but returns (document, score) pairs
    so callers can inspect similarity scores.
    """
    vector_store, mongo_client = _connect_vector_store()
    try:
        retrieved_with_scores = vector_store.similarity_search_with_score(query=query, k=top_k)
        return retrieved_with_scores
    finally:
        mongo_client.close()


def format_retrieved_context(documents: list) -> str:
    """
    Format a list of retrieved documents into a single context string
    suitable for the LLM prompt (with source and page metadata).
    """
    context_blocks = []
    for index, doc in enumerate(documents, 1):
        source_file = doc.metadata.get("source_file", "Unknown")
        page = doc.metadata.get("page", "Unknown")
        context_blocks.append(
            f"[Document {index}]\n"
            f"Source: {source_file}, Page: {page})\n"
            f"Content:\n{doc.page_content}\n"
        )
    return "\n---\n".join(context_blocks)


def debug_collection():
    """
    Print diagnostic info about the MongoDB collection: document count,
    sample document structure, indexes, and vector search index status.
    Returns the document count.
    """
    mongo_client = MongoClient(MONGO_DB_URL, tlsCAFile=certifi.where())
    collection = mongo_client[DB_NAME][COLLECTION_NAME]

    print("=" * 50)
    print("DEBUG: MongoDB Collection Status")
    print("=" * 50)

    document_count = collection.count_documents({})
    print(f"\nTotal documents in collection: {document_count}")

    if document_count > 0:
        sample_document = collection.find_one()
        print(f"\nSample document fields: {list(sample_document.keys())}")
        if "embedding" in sample_document:
            print(f"Embedding field exists with {len(sample_document['embedding'])} dimensions")
        else:
            print("WARNING: 'embedding' field NOT found!")
            print(f"Available fields: {list(sample_document.keys())}")

    print("\nIndexes on collection:")
    for index_spec in collection.list_indexes():
        print(f"  - {index_spec['name']}: {index_spec.get('key', 'N/A')}")

    try:
        search_indexes = list(collection.list_search_indexes())
        print(f"\nVector Search Indexes: {len(search_indexes)}")
        for search_index in search_indexes:
            print(f"  - Name: {search_index.get('name')}")
            print(f"    Status: {search_index.get('status', 'unknown')}")
            print(f"    Definition: {search_index.get('latestDefinition', search_index.get('definition', 'N/A'))}")
    except Exception as e:
        print(f"\nCould not list search indexes: {e}")

    mongo_client.close()
    return document_count


def main():
    """
    CLI entry point: validate environment variables, run collection debug,
    then run a sample retrieval with scores and print formatted context.
    """
    print("=" * 50)
    print("Naive RAG - Retrieval Test")
    print("=" * 50)

    if not MONGO_DB_URL:
        raise ValueError("MONGO_DB_URL environment variable not set")
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY environment variable not set")

    document_count = debug_collection()
    if document_count == 0:
        print("\n❌ No documents found! Run ingestion.py first.")
        return

    print("\n" + "=" * 50)
    print("Running Retrieval Test")
    print("=" * 50)

    test_query = "How do I retrieve all users in SimpliGov using the API, including deleted users?"
    print(f"\nQuery: {test_query}")
    print("-" * 50)

    hits_with_scores = retrieve_documents_with_scores(test_query, top_k=3)
    print(f"\nRetrieved {len(hits_with_scores)} documents:\n")

    for doc_number, (doc, score) in enumerate(hits_with_scores, 1):
        print(f"--- Document {doc_number} (Score: {score:.4f}) ---")
        print(f"Source: {doc.metadata.get('source_file', 'Unknown')}")
        print(f"Page: {doc.metadata.get('page', 'Unknown')}")
        print(f"Content preview: {doc.page_content[:300]}...")
        print()

    documents_only = [doc for doc, _ in hits_with_scores]
    formatted_context = format_retrieved_context(documents_only)
    print("\n" + "=" * 50)
    print("Formatted Context for LLM:")
    print("=" * 50)
    print(formatted_context[:1000] + "..." if len(formatted_context) > 1000 else formatted_context)


if __name__ == "__main__":
    main()
