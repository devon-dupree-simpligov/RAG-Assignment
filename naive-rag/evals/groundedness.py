"""
Groundedness evaluation for the naive RAG pipeline.
Checks whether model answers are fully supported by the retrieved context (no hallucinations).
"""

import os
import sys
import json
import certifi
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_mongodb import MongoDBAtlasVectorSearch
from pymongo import MongoClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
load_dotenv()

from constants import (
    RAG_PROMPT_TEMPLATE,
    TEST_CASES,
    MONGO_DB_URL,
    DB_NAME,
    COLLECTION_NAME,
    INDEX_NAME,
    GENERATION_MODEL,
    JUDGE_MODEL,
    OPENAI_API_KEY,
    DEFAULT_TOP_K,
    TEMPERATURE,
)

# Evaluation configuration (same as retrieval/generation top-k)
DEFAULT_K = DEFAULT_TOP_K

GROUNDEDNESS_JUDGE_PROMPT = """You are a groundedness evaluator. Your task is to determine if the given answer is fully supported by the provided context.

An answer is GROUNDED if:
- Every claim and statement in the answer can be traced back to information in the context
- The answer does not include information that isn't present in the context
- The answer does not make assumptions or inferences beyond what the context supports

An answer is NOT GROUNDED if:
- It contains claims not supported by the context (hallucinations)
- It adds information or details not present in the context
- It makes unsupported generalizations or conclusions

Context:
{context}

Question: {question}

Answer to evaluate:
{answer}

Evaluate the groundedness of this answer. First, briefly explain your reasoning (2-3 sentences), then provide your verdict.

Respond in this exact format:
REASONING: <your brief explanation>
VERDICT: <GROUNDED or NOT_GROUNDED>"""


def _vector_store_and_client():
    """
    Connect to MongoDB and build the vector store for similarity search.
    Returns (vector_store, mongo_client). Caller must close the client when done.
    """
    client = MongoClient(MONGO_DB_URL, tlsCAFile=certifi.where())
    collection = client[DB_NAME][COLLECTION_NAME]
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small", openai_api_key=OPENAI_API_KEY)
    vector_store = MongoDBAtlasVectorSearch(
        collection=collection, embedding=embeddings, index_name=INDEX_NAME
    )
    return vector_store, client


def _fetch_docs(query: str, k: int = DEFAULT_K) -> list:
    """Retrieve the top-k most similar documents for the given query."""
    vector_store, client = _vector_store_and_client()
    try:
        return vector_store.similarity_search(query=query, k=k)
    finally:
        client.close()


def _docs_to_context(documents: list) -> str:
    """Format a list of retrieved documents into a single context string for the LLM."""
    context_parts = []
    for index, doc in enumerate(documents, 1):
        source_file = doc.metadata.get("source_file", "Unknown")
        page = doc.metadata.get("page", "Unknown")
        context_parts.append(
            f"[Document {index}]\n"
            f"Source: {source_file}, Page: {page})\n"
            f"Content:\n{doc.page_content}\n"
        )
    return "\n---\n".join(context_parts)


def _run_rag(question: str, context: str) -> str:
    """Generate an answer from the question and context using the shared RAG prompt."""
    prompt = ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE)
    llm = ChatOpenAI(model=GENERATION_MODEL, temperature=TEMPERATURE, openai_api_key=OPENAI_API_KEY)
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({"context": context, "question": question})


def _groundedness_judge_chain():
    """Build the LLM chain that evaluates groundedness and outputs REASONING + VERDICT."""
    prompt = ChatPromptTemplate.from_template(GROUNDEDNESS_JUDGE_PROMPT)
    llm = ChatOpenAI(model=JUDGE_MODEL, temperature=0.0, openai_api_key=OPENAI_API_KEY)
    return prompt | llm | StrOutputParser()


def _assess_groundedness(judge_chain, question: str, context: str, answer: str) -> dict:
    """
    Invoke the groundedness judge and parse the response for REASONING and VERDICT.
    Returns dict with is_grounded (bool), reasoning (str), and raw_response (str).
    """
    raw_response = judge_chain.invoke({"question": question, "context": context, "answer": answer})
    reasoning = ""
    if "REASONING:" in raw_response:
        start = raw_response.find("REASONING:") + len("REASONING:")
        end = raw_response.find("VERDICT:")
        if end > start:
            reasoning = raw_response[start:end].strip()
    is_grounded = (
        "VERDICT: GROUNDED" in raw_response.upper()
        and "NOT_GROUNDED" not in raw_response.upper()
    )
    return {"is_grounded": is_grounded, "reasoning": reasoning, "raw_response": raw_response}


def evaluate_groundedness(question: str, k: int = DEFAULT_K, verbose: bool = False) -> dict:
    """
    Evaluate groundedness for a single question: retrieve docs, run RAG, then judge
    whether the answer is fully supported by the context.
    Returns a dict with question, k, retrieved count, is_grounded, reasoning, answer, sources.
    """
    retrieved_docs = _fetch_docs(question, k=k)
    if not retrieved_docs:
        return {
            "question": question,
            "k": k,
            "retrieved": 0,
            "is_grounded": False,
            "reasoning": "No documents retrieved",
            "answer": "",
            "context": "",
        }

    context = _docs_to_context(retrieved_docs)
    answer = _run_rag(question, context)
    judge_chain = _groundedness_judge_chain()
    assessment = _assess_groundedness(judge_chain, question, context, answer)

    result = {
        "question": question,
        "k": k,
        "retrieved": len(retrieved_docs),
        "is_grounded": assessment["is_grounded"],
        "reasoning": assessment["reasoning"],
        "answer": answer,
        "sources": [
            {"file": doc.metadata.get("source_file", "Unknown")} for doc in retrieved_docs
        ],
    }
    if verbose:
        result["context"] = context
        result["raw_judgment"] = assessment["raw_response"]
    return result


def run_evaluation(test_cases: list = None, k: int = DEFAULT_K, verbose: bool = False) -> dict:
    """
    Run groundedness evaluation over a list of test cases (default: TEST_CASES).
    Returns a summary dict with aggregate metrics and per-question results.
    """
    cases = test_cases if test_cases is not None else TEST_CASES

    print("=" * 60)
    print("Naive RAG - Groundedness Evaluation")
    print("=" * 60)
    print(f"\nConfiguration:")
    print(f"  - k (documents retrieved): {k}")
    print(f"  - Generation model: {GENERATION_MODEL}")
    print(f"  - Judge model: {JUDGE_MODEL}")
    print(f"  - Test cases: {len(cases)}")
    print("\n" + "-" * 60)

    results = []
    grounded_count = 0
    for index, test_case in enumerate(cases, 1):
        question = test_case["question"]
        print(f"\n[{index}/{len(cases)}] {test_case['id']}")
        print(f"    Q: {question[:60]}...")
        result = evaluate_groundedness(question, k=k, verbose=verbose)
        result["test_id"] = test_case["id"]
        result["description"] = test_case.get("description", "")
        results.append(result)
        if result["is_grounded"]:
            grounded_count += 1
            print(f"    ✅ GROUNDED")
        else:
            print(f"    ❌ NOT GROUNDED")
        if result["reasoning"]:
            print(f"    Reason: {result['reasoning'][:80]}...")

    groundedness_rate = grounded_count / len(results) if results else 0
    summary = {
        "k": k,
        "num_test_cases": len(cases),
        "grounded_count": grounded_count,
        "not_grounded_count": len(results) - grounded_count,
        "groundedness_rate": groundedness_rate,
        "results": results,
    }

    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"\n📊 Aggregate Metrics:")
    print(f"   Groundedness Rate: {groundedness_rate:.2%}")
    print(f"   Grounded: {grounded_count} / {len(results)}")
    print(f"   Not Grounded: {len(results) - grounded_count} / {len(results)}")
    print(f"\n📋 Per-Query Breakdown:")
    for result in results:
        status = "✅" if result["is_grounded"] else "❌"
        print(f"   {status} {result['test_id']}")
    not_grounded_results = [result for result in results if not result["is_grounded"]]
    if not_grounded_results:
        print(f"\n⚠️  Not Grounded Cases (potential hallucinations):")
        for result in not_grounded_results:
            print(f"\n   {result['test_id']}:")
            print(f"   Q: {result['question'][:60]}...")
            print(f"   Reason: {result['reasoning']}")

    return summary


def main():
    """
    CLI entry point: validate environment variables, parse args,
    then run either a single-question evaluation or full evaluation over test cases.
    """
    if not MONGO_DB_URL:
        raise ValueError("MONGO_DB_URL environment variable not set")
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY environment variable not set")

    import argparse
    parser = argparse.ArgumentParser(description="Run groundedness evaluation on Naive RAG")
    parser.add_argument("-k", type=int, default=DEFAULT_K, help=f"Number of documents to retrieve (default: {DEFAULT_K})")
    parser.add_argument("-v", "--verbose", action="store_true", help="Include full context and judgments in output")
    parser.add_argument("--output", type=str, help="Save results to JSON file")
    parser.add_argument("--question", type=str, help="Evaluate a single custom question")
    args = parser.parse_args()

    if args.question:
        print(f"\nEvaluating groundedness for single question with k={args.k}")
        print("-" * 60)
        result = evaluate_groundedness(args.question, k=args.k, verbose=True)
        print(f"\nQuestion: {result['question']}")
        print(f"\nAnswer:\n{result['answer']}")
        print(f"\n{'✅ GROUNDED' if result['is_grounded'] else '❌ NOT GROUNDED'}")
        print(f"Reasoning: {result['reasoning']}")
        print(f"\nSources used:")
        for source in result["sources"]:
            print(f"  • {source['file']}")
    else:
        summary = run_evaluation(k=args.k, verbose=args.verbose)
        if args.output:
            with open(args.output, "w") as f:
                json.dump(summary, f, indent=2)
            print(f"\n💾 Results saved to: {args.output}")


if __name__ == "__main__":
    main()
