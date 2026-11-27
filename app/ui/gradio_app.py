"""Gradio chat UI.  Run:  python -m app.ui.gradio_app

- every browser tab gets its own Langfuse session_id (all turns grouped in Sessions view)
- the Like/Dislike buttons write a `user_feedback` score onto that answer's trace
- sources + a direct link to the trace are shown under the chat
"""

import atexit
import logging
import uuid

import gradio as gr

from app.core.observability import init_langfuse, trace_url
from app.rag.pipeline import RagResult, answer

logging.basicConfig(level=logging.INFO)
langfuse = init_langfuse()
atexit.register(langfuse.flush)


def _text(content) -> str:
    """Gradio may hand back content as a str or as a list of content blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(_text(c) for c in content)
    if isinstance(content, dict):
        return str(content.get("text") or content.get("content") or "")
    return str(content or "")


def _sources_md(result: RagResult) -> str:
    lines = [f"**Status:** `{result.status}`" + (f" · model `{result.model}`" if result.model else "")]
    if url := trace_url(result.trace_id):
        lines.append(f"[Open trace in Langfuse]({url})")
    for i, h in enumerate(result.sources, 1):
        snippet = h.text[:220].replace("\n", " ")
        lines.append(f"**[{i}]** `{h.source}` (score {h.score:.3f}): {snippet}…")
    return "\n\n".join(lines)


def respond(message: str, chat: list, session_id: str, user_id: str, trace_map: dict):
    session_id = session_id or str(uuid.uuid4())
    message = (message or "").strip()
    if not message:
        return "", chat, session_id, trace_map, gr.update()
    history = [{"role": m["role"], "content": _text(m["content"])} for m in chat]
    result = answer(message, history, user_id=(user_id or "anonymous").strip(), session_id=session_id, tags=["ui"])
    chat = [*chat, {"role": "user", "content": message}, {"role": "assistant", "content": result.answer}]
    trace_map = {**trace_map, len(chat) - 1: result.trace_id}
    return "", chat, session_id, trace_map, _sources_md(result)


def on_feedback(trace_map: dict, data: gr.LikeData):
    index = data.index[0] if isinstance(data.index, (list, tuple)) else data.index
    trace_id = trace_map.get(index)
    if trace_id is None or data.liked not in (True, False):
        return
    langfuse.create_score(
        name="user_feedback",
        value=1.0 if data.liked else 0.0,
        data_type="BOOLEAN",
        trace_id=trace_id,
        comment=_text(data.value)[:500],
    )


def new_chat():
    return [], str(uuid.uuid4()), {}, ""


with gr.Blocks(title="RAG Chatbot · Langfuse observability") as demo:
    gr.Markdown("## RAG Chatbot\nAnswers come only from your ingested documents. Rate answers with 👍/👎.")
    session_id = gr.State("")
    trace_map = gr.State({})
    with gr.Row():
        user_id = gr.Textbox(label="User ID (for per-user analytics)", value="demo-user", scale=3)
        clear = gr.Button("New chat", scale=1)
    chatbot = gr.Chatbot(height=460, label="Chat")
    msg = gr.Textbox(placeholder="Ask about your documents…", show_label=False, autofocus=True)
    with gr.Accordion("Sources & trace", open=False):
        sources = gr.Markdown()

    msg.submit(respond, [msg, chatbot, session_id, user_id, trace_map], [msg, chatbot, session_id, trace_map, sources])
    chatbot.like(on_feedback, [trace_map], None)
    clear.click(new_chat, None, [chatbot, session_id, trace_map, sources])


if __name__ == "__main__":
    demo.queue(default_concurrency_limit=8).launch()
