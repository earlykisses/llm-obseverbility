"""Create a RAG prompt version in Langfuse Prompt Management under a label.

  python -m scripts.seed_prompts                         # v1 -> label production (first setup)
  python -m scripts.seed_prompts --prompt v2 --label staging
  python -m scripts.seed_prompts --promote 3             # move the `production` label to Langfuse version 3

The app serves whatever version carries PROMPT_LABEL (default production) and picks up label moves within 60 s.
Evaluate a candidate first:  PROMPT_LABEL=staging python -m evals.run_experiment --split dev --label v2-prompt
"""

import argparse

from app.core.config import get_settings
from app.core.observability import init_langfuse
from app.rag.prompts import PROMPT_VERSIONS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", choices=sorted(PROMPT_VERSIONS), default="v1")
    ap.add_argument("--label", default=None, help="label for the new version (default: PROMPT_LABEL)")
    ap.add_argument("--promote", type=int, help="move the production label to this existing Langfuse version")
    args = ap.parse_args()
    s = get_settings()
    langfuse = init_langfuse()

    if args.promote:
        langfuse.update_prompt(name=s.prompt_name, version=args.promote, new_labels=["production"])
        print(f"'{s.prompt_name}' version {args.promote} now has the production label.")
        return

    label = args.label or s.prompt_label
    prompt = langfuse.create_prompt(
        name=s.prompt_name,
        prompt=PROMPT_VERSIONS[args.prompt],
        type="chat",
        labels=[label],
        config={"temperature": s.temperature, "source": f"app/rag/prompts.py:{args.prompt}"},
        commit_message=f"{args.prompt} from code",
    )
    print(f"Created '{s.prompt_name}' version {prompt.version} ({args.prompt}) with label '{label}'.")


if __name__ == "__main__":
    main()
