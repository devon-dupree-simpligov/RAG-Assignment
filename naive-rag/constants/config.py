"""
All constants for the naive RAG pipeline: env, MongoDB, models, prompts, test cases, and top-k.
Load dotenv once here so OPENAI_API_KEY and MONGO_DB_URL are available.
"""

import os

from dotenv import load_dotenv

load_dotenv()

# -----------------------------------------------------------------------------
# Environment
# -----------------------------------------------------------------------------
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
MONGO_DB_URL = os.getenv("MONGO_DB_URL")

# -----------------------------------------------------------------------------
# Retrieval / evaluation
# -----------------------------------------------------------------------------
DEFAULT_TOP_K = 5

# -----------------------------------------------------------------------------
# MongoDB (must match across ingestion, retrieval, and evals)
# -----------------------------------------------------------------------------
DB_NAME = "rag_homework"
COLLECTION_NAME = "naive_rag"
INDEX_NAME = "naive"

# -----------------------------------------------------------------------------
# Models
# -----------------------------------------------------------------------------
GENERATION_MODEL = "gpt-4o-mini"
JUDGE_MODEL = "gpt-4o-mini"
TEMPERATURE = 0.0

# -----------------------------------------------------------------------------
# Prompts
# -----------------------------------------------------------------------------
RAG_PROMPT_TEMPLATE = """You are a helpful assistant that answers questions using the provided context from the SimpliGov API documentation.

Use ONLY the information explicitly available in the context below. Do not make assumptions or use outside knowledge.
- If the context fully answers the question, provide a clear and concise response.
- If the context partially answers the question, explain what can be answered and clearly state what information is missing.
- If the context does not answer the question at all, say that the information is not available in the provided documentation.

When applicable, include:
- API endpoint paths
- Supported query parameters
- Example usage or behavior described in the documentation

Context:
{context}

Question:
{question}

Answer:
"""

# -----------------------------------------------------------------------------
# Test cases
# -----------------------------------------------------------------------------
TEST_CASES = [
    {
        "id": "api_authentication",
        "question": "How do I authenticate to the SimpliGov API using OAuth 2.0?",
        "description": "Bearer token generation and required request parameters"
    },
    {
        "id": "current_user",
        "question": "How do I retrieve information about the currently authenticated user?",
        "description": "GET current user endpoint and response fields"
    },
    {
        "id": "get_all_users",
        "question": "How do I retrieve all users using the SimpliGov API?",
        "description": "GET /api/v1/users endpoint"
    },
    {
        "id": "filter_users_by_role",
        "question": "How do I filter users by role when retrieving users?",
        "description": "OData role filtering on the users endpoint"
    },
    {
        "id": "create_user",
        "question": "How do I create a new user using the SimpliGov API?",
        "description": "User upsert endpoint and required fields"
    },
    {
        "id": "assign_users_to_department",
        "question": "How do I assign users to a department by department ID?",
        "description": "Department user assignment endpoint"
    },
    {
        "id": "create_security_role",
        "question": "How do I create a new security role?",
        "description": "Role upsert endpoint"
    },
    {
        "id": "set_role_permissions",
        "question": "How do I update permissions for a security role?",
        "description": "Role permission assignment endpoint"
    }
]

EXAMPLE_QUESTIONS = [
    "How do I authenticate to the SimpliGov API and retrieve information about the current user?",
    "How can I create a new user, assign them to departments, and set their roles using the SimpliGov API?",
    "How do I create a custom user profile field and later retrieve or delete it using the SimpliGov API?",
]
