import os
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from retrieval import retrieve_documents, format_retrieved_context
from constants import (
    RAG_PROMPT_TEMPLATE,
    EXAMPLE_QUESTIONS,
    GENERATION_MODEL,
    OPENAI_API_KEY,
    DEFAULT_TOP_K,
    TEMPERATURE,
)

load_dotenv()


def build_answer_chain():
    """
    Build the RAG chain: prompt template -> LLM -> string output parser.
    Returns a runnable chain that accepts dict with keys 'context' and 'question'.
    """
    prompt = ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE)
    llm = ChatOpenAI(
        model=GENERATION_MODEL,
        temperature=TEMPERATURE,
        openai_api_key=OPENAI_API_KEY,
    )
    return prompt | llm | StrOutputParser()


def generate_answer(question: str, top_k: int = DEFAULT_TOP_K, verbose: bool = False) -> dict:
    """
    Answer a question using the naive RAG pipeline: retrieve top_k documents,
    format as context, then generate an answer with the LLM.
    Returns a dict with 'answer', 'sources', and optionally 'retrieved_documents' when verbose.
    """
    retrieved_docs = retrieve_documents(question, top_k=top_k)
    if not retrieved_docs:
        return {
            "answer": "I couldn't find any relevant information to answer your question.",
            "sources": [],
        }

    context = format_retrieved_context(retrieved_docs)
    chain = build_answer_chain()
    answer_text = chain.invoke({"context": context, "question": question})

    # Sources: file and page come from chunk metadata set at ingestion.
    # PyPDFLoader uses 0-based page numbers (first page = 0); convert to 1-based for display.
    def _page_for_display(meta):
        p = meta.get("page", "Unknown")
        if isinstance(p, int) and p >= 0:
            return p + 1
        return p

    response = {
        "answer": answer_text,
        "sources": [
            {
                "file": doc.metadata.get("source_file", "Unknown"),
                "page": _page_for_display(doc.metadata),
            }
            for doc in retrieved_docs
        ],
    }
    if verbose:
        response["retrieved_documents"] = [
            {"content": doc.page_content, "metadata": doc.metadata} for doc in retrieved_docs
        ]
    return response


def interactive_mode():
    """
    Run an interactive Q&A loop: prompt for a question, run RAG,
    print the answer and sources, repeat until the user types quit/exit.
    """
    print("\n" + "=" * 60)
    print("Naive RAG - Interactive Q&A")
    print("Ask questions about the SimpliGov API Documentation")
    print("Type 'quit' or 'exit' to end the session")
    print("=" * 60)

    while True:
        print()
        question = input("Your question: ").strip()
        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            print("\nGoodbye!")
            break

        print("\n🔍 Retrieving relevant documents...")
        print("🤖 Generating answer...\n")
        try:
            result = generate_answer(question, verbose=False)
            print("-" * 50)
            print("Answer:")
            print("-" * 50)
            print(result["answer"])
            print("\n📚 Sources:")
            for source in result["sources"]:
                print(f"  • {source['file']}, Page: {source['page']})")
        except Exception as e:
            print(f"❌ Error: {e}")


def _print_result(result: dict):
    """Print the answer and source list from a generate_answer result dict."""
    print("-" * 50)
    print("Answer:")
    print("-" * 50)
    print(result["answer"])
    print("\n📚 Sources:")
    for source in result["sources"]:
        print(f"  • {source['file']}, Page: {source['page']})")


def main():
    """
    CLI entry point: validate API key, show example questions, then either
    run interactive mode, a numbered example question, or a custom question.
    """
    print("=" * 50)
    print("Naive RAG - Generation Pipeline")
    print("=" * 50)

    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY environment variable not set")

    print("\n📋 Example Questions Available:")
    for index, example_question in enumerate(EXAMPLE_QUESTIONS, 1):
        print(f"  {index}. {example_question}")
    print("\n" + "-" * 50)
    choice = input("Enter question number (1-3), 'i' for interactive mode, or your own question: ").strip()

    if choice.lower() == "i":
        interactive_mode()
        return

    if choice in ("1", "2", "3"):
        question = EXAMPLE_QUESTIONS[int(choice) - 1]
        print(f"\n📝 Question: {question}\n")
        print("🔍 Retrieving relevant documents...")
        print("🤖 Generating answer...\n")
        result = generate_answer(question, verbose=True)
        _print_result(result)
    elif choice:
        print(f"\n📝 Question: {choice}\n")
        print("🔍 Retrieving relevant documents...")
        print("🤖 Generating answer...\n")
        result = generate_answer(choice, verbose=False)
        _print_result(result)
    else:
        print("\n👋 No question provided. Run again to try!")


if __name__ == "__main__":
    main()
