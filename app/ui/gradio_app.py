"""Gradio chat UI: a client of the HTTP API (same auth, validation, metrics and logs as any other client).

Mounted by the API at /ui (python -m app.api). Standalone against a running API: python -m app.ui.gradio_app

- each browser tab gets its own session_id (turns grouped in Langfuse Sessions)
- 👍/👎 call POST /v1/feedback, which scores that answer's trace
"""

import logging
import uuid

import gradio as gr
import httpx

from app.core.config import get_settings

log = logging.getLogger(__name__)
TIMEOUT = httpx.Timeout(90.0, connect=5.0)  # an answer can wait on Groq rate limits


def _client() -> httpx.Client:
    s = get_settings()
    key = s.api_key_list[0] if s.api_key_list else ""
    return httpx.Client(base_url=s.api_base_url, headers={"X-API-Key": key}, timeout=TIMEOUT)


def _text(content) -> str:
    """Gradio may hand back content as a str or as a list of content blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(_text(c) for c in content)
    if isinstance(content, dict):
        return str(content.get("text") or content.get("content") or "")
    return str(content or "")


def _sources_md(data: dict) -> str:
    lines = [
        f"**Status:** `{data['status']}`"
        + (f" · model `{data['model']}`" if data.get("model") else "")
        + (" · ⚡ from cache" if data.get("cached") else "")
    ]
    lines.append(f"request `{data['request_id']}` · {data['latency_ms']} ms")
    if data.get("trace_url"):
        lines.append(f"[Open trace in Langfuse]({data['trace_url']})")
    for i, s in enumerate(data.get("sources", []), 1):
        snippet = s["snippet"][:220].replace("\n", " ")
        lines.append(f"**[{i}]** `{s['doc_name']}` p.{s['page']} (score {s['score']:.3f}): {snippet}…")
    return "\n\n".join(lines)


def _error_text(resp: httpx.Response) -> str:
    try:
        err = resp.json().get("error", {})
        return f"⚠️ {err.get('message', resp.reason_phrase)} (request {err.get('request_id', '?')})"
    except ValueError:
        return f"⚠️ HTTP {resp.status_code}"


def respond(message: str, chat: list, session_id: str, user_id: str, trace_map: dict):
    session_id = session_id or str(uuid.uuid4())
    message = (message or "").strip()
    if not message:
        return "", chat, session_id, trace_map, gr.update()
    # No history in the payload: the API keeps it server-side per session (stateless API, any replica can answer).
    payload = {"question": message, "session_id": session_id, "user_id": (user_id or "").strip() or None}
    try:
        with _client() as client:
            resp = client.post("/v1/chat", json=payload)
    except httpx.HTTPError as exc:
        log.warning("API unreachable: %s", exc)
        reply, details, trace_id = "⚠️ The API is unreachable. Is `python -m app.api` running?", "", None
    else:
        if resp.status_code in (200, 503) and "answer" in resp.text:  # 503 = LLM outage, body still has a message
            data = resp.json()
            reply, details, trace_id = data["answer"], _sources_md(data), data.get("trace_id")
        else:
            reply, details, trace_id = _error_text(resp), "", None
    chat = [*chat, {"role": "user", "content": message}, {"role": "assistant", "content": reply}]
    trace_map = {**trace_map, len(chat) - 1: trace_id}
    return "", chat, session_id, trace_map, details


def on_feedback(trace_map: dict, data: gr.LikeData):
    index = data.index[0] if isinstance(data.index, (list, tuple)) else data.index
    trace_id = trace_map.get(index)
    if trace_id is None or data.liked not in (True, False):
        return
    try:
        with _client() as client:
            client.post("/v1/feedback", json={"trace_id": trace_id, "value": int(bool(data.liked))})
    except httpx.HTTPError as exc:
        log.warning("feedback not sent: %s", exc)


def new_chat():
    return [], str(uuid.uuid4()), {}, ""


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="FinanceBench RAG · observability demo") as demo:
        gr.Markdown(
            "## FinanceBench RAG\nAnswers come only from 84 indexed SEC filings (32 companies). "
            "Rate answers with 👍/👎."
        )
        session_id = gr.State("")
        trace_map = gr.State({})
        with gr.Row():
            user_id = gr.Textbox(label="User ID (for per-user analytics)", value="demo-user", scale=3)
            clear = gr.Button("New chat", scale=1)
        chatbot = gr.Chatbot(height=460, label="Chat")
        msg = gr.Textbox(placeholder="e.g. What was 3M's FY2018 capital expenditure?", show_label=False, autofocus=True)
        with gr.Accordion("Sources & trace", open=False):
            sources = gr.Markdown()

        msg.submit(
            respond, [msg, chatbot, session_id, user_id, trace_map], [msg, chatbot, session_id, trace_map, sources]
        )
        chatbot.like(on_feedback, [trace_map], None)
        clear.click(new_chat, None, [chatbot, session_id, trace_map, sources])
    return demo


if __name__ == "__main__":
    build_ui().queue(default_concurrency_limit=8).launch()
