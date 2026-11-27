"""Create the RAG prompt in Langfuse Prompt Management with the `production` label.

  python -m scripts.seed_prompts

Afterwards edit it in the Langfuse UI; the app picks up the new `production` version within 60 s.
"""

from app.core.config import get_settings
from app.core.observability import init_langfuse
from app.rag.prompts import RAG_PROMPT_FALLBACK


def main() -> None:
    s = get_settings()
    langfuse = init_langfuse()
    prompt = langfuse.create_prompt(
        name=s.prompt_name,
        prompt=RAG_PROMPT_FALLBACK,
        type="chat",
        labels=[s.prompt_label],
        config={"temperature": s.temperature},
        commit_message="Initial RAG prompt from code",
    )
    print(f"Created prompt '{s.prompt_name}' version {prompt.version} with label '{s.prompt_label}'.")


if __name__ == "__main__":
    main()
