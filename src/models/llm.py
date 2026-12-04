
import ollama


MODEL_NAME = "qwen2.5:1.5b"


def generate_response(prompt: str) -> str:
    """Generate a normal text response from the local LLM."""

    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {"role": "user", "content": prompt}
        ],
        options={"temperature": 0.2},
    )

    return response["message"]["content"]


def generate_structured_response(prompt: str, schema: dict) -> str:
    """Generate a response constrained by a JSON schema."""

    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {"role": "user", "content": prompt}
        ],
        format=schema,
        options={"temperature": 0},
    )

    return response["message"]["content"]
