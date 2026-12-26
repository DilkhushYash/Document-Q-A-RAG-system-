import json
import os
import uuid

import streamlit as st

from document_processor import (
    DOCUMENTS_DIR,
    SUPPORTED_EXTENSIONS,
    create_chunks,
    extract_document_bytes,
    load_uploaded_documents,
    save_chunks,
)
from rag_pipeline import (
    MODEL_PRICING_PER_1M,
    build_context_and_sources,
    calculate_cost,
    extract_cited_sources,
    generate_answer_stream,
    get_conversational_reply,
    get_default_model_pricing,
    get_groq_client,
    get_groq_model,
    load_embedding_model,
    retrieve_evidence,
)
from vector_store import (
    INDEX_PATH,
    METADATA_PATH,
    build_vector_store,
    load_vector_store,
)


st.set_page_config(
    page_title="Document Q&A Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="auto",
)


def inject_responsive_styles():
    """Layout-only responsive CSS preserving native Light/Dark theme colors."""
    st.html(
        """<style>
.block-container {
    max-width: 1100px;
    padding-top: clamp(1rem, 2.5vw, 2rem);
    padding-bottom: clamp(2rem, 4vw, 3.5rem);
    padding-left: clamp(0.75rem, 2.5vw, 2rem);
    padding-right: clamp(0.75rem, 2.5vw, 2rem);
}
h1 {
    font-size: clamp(1.4rem, 3.2vw, 2.15rem) !important;
    line-height: 1.2 !important;
    margin-bottom: 0.25rem !important;
}
[data-testid="stChatMessageContent"],
[data-testid="stExpander"] summary,
[data-testid="stSidebar"] button p {
    overflow-wrap: anywhere;
    word-break: break-word;
}
[data-testid="stCodeBlock"] pre,
[data-testid="stCodeBlock"] code {
    white-space: pre-wrap !important;
    overflow-wrap: anywhere !important;
}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
    gap: 0.55rem;
}
@media (max-width: 768px) {
    .block-container {
        padding-top: 0.9rem;
        padding-left: 0.75rem;
        padding-right: 0.75rem;
    }
    button[kind="primary"],
    button[kind="secondary"] {
        min-height: 2.5rem;
    }
    [data-testid="stChatMessage"] {
        padding: 0.65rem 0.5rem;
    }
}
</style>"""
    )


def get_config_value(key: str, default: str | None = None) -> str | None:
    """Read configuration from environment variables or Streamlit secrets."""
    value = os.getenv(key)
    if value:
        return value

    try:
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass

    return default


@st.cache_resource
def get_cached_embedding_model():
    return load_embedding_model()


@st.cache_resource
def get_cached_groq_client(api_key: str):
    return get_groq_client(api_key=api_key)


def create_empty_chat(title: str = "New Chat") -> dict:
    return {
        "title": title,
        "messages": [],
        "index": None,
        "metadata": [],
        "files": [],
        "uploader_key": 0,
    }


def format_chat_title(filenames: list[str]) -> str:
    if not filenames:
        return "New Chat"
    if len(filenames) == 1:
        return filenames[0]
    return f"{filenames[0]} (+{len(filenames) - 1})"


def init_session_state():
    """Initialize empty multi-chat state; chatting stays disabled until documents are uploaded."""
    if "chats" in st.session_state and st.session_state.chats:
        return

    chat_id = uuid.uuid4().hex[:8]
    st.session_state.chats = {chat_id: create_empty_chat()}
    st.session_state.active_chat_id = chat_id


def add_new_chat():
    chat_id = uuid.uuid4().hex[:8]
    st.session_state.chats[chat_id] = create_empty_chat()
    st.session_state.active_chat_id = chat_id


def list_saved_documents() -> list[str]:
    """Return sorted PDF/TXT filenames currently stored in data/documents/."""
    if not DOCUMENTS_DIR.exists():
        return []
    return sorted(
        p.name
        for p in DOCUMENTS_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def get_previous_index_info() -> tuple[list[str], int]:
    """Inspect data/index/ and return (filenames, chunk_count)."""
    if not INDEX_PATH.exists() or not METADATA_PATH.exists():
        return [], 0
    try:
        with METADATA_PATH.open("r", encoding="utf-8") as file:
            metadata = [json.loads(line) for line in file if line.strip()]
        files = sorted({item["source"] for item in metadata})
        return files, len(metadata)
    except Exception:
        return [], 0


def load_previous_index_into_chat(chat: dict) -> bool:
    """Load existing data/index/ into the active chat without re-embedding."""
    index, metadata = load_vector_store()
    files = sorted({item["source"] for item in metadata})
    if not files:
        return False
    chat["index"] = index
    chat["metadata"] = metadata
    chat["files"] = files
    chat["title"] = format_chat_title(files)
    chat["messages"] = []
    chat["uploader_key"] += 1
    return True


def process_saved_documents_into_chat(
    filenames: list[str], chat: dict, embedding_model
) -> tuple[list[str], int]:
    """Process selected files from data/documents/ through the standard RAG pipeline."""
    documents = []
    processed = []
    for name in filenames:
        file_path = DOCUMENTS_DIR / name
        if not file_path.is_file():
            continue
        extracted = extract_document_bytes(file_path.read_bytes(), name)
        if extracted:
            documents.extend(extracted)
            processed.append(name)

    if not documents:
        return [], 0

    chunks = create_chunks(documents)
    save_chunks(chunks)
    index = build_vector_store(chunks, embedding_model)

    chat["index"] = index
    chat["metadata"] = chunks
    chat["files"] = processed
    chat["title"] = format_chat_title(processed)
    chat["messages"] = []
    chat["uploader_key"] += 1
    return processed, len(chunks)


def render_uploader(active_chat_id: str, active_chat: dict, embedding_model, location: str):
    """Render a single file uploader instance for the active chat."""
    uploaded_files = st.file_uploader(
        "Upload PDF or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        key=f"uploader_{location}_{active_chat_id}_{active_chat['uploader_key']}",
        help="Select one or more PDF/TXT files to extract, chunk, and index for this chat.",
    )

    if st.button(
        "Process Documents",
        key=f"process_{location}_{active_chat_id}",
        use_container_width=True,
        type="primary" if location == "main" else "secondary",
        disabled=not uploaded_files,
    ):
        with st.spinner("Extracting, chunking, and indexing documents..."):
            try:
                documents, processed, skipped = load_uploaded_documents(
                    uploaded_files, save_to_disk=True
                )

                if skipped:
                    st.warning(
                        f"Skipped empty or unsupported files: {', '.join(skipped)}"
                    )

                if not documents:
                    st.error("No readable text found in the uploaded files.")
                else:
                    chunks = create_chunks(documents)
                    save_chunks(chunks)
                    index = build_vector_store(chunks, embedding_model)

                    active_chat["index"] = index
                    active_chat["metadata"] = chunks
                    active_chat["files"] = processed
                    active_chat["title"] = format_chat_title(processed)
                    active_chat["messages"] = []
                    active_chat["uploader_key"] += 1
                    st.rerun()
            except Exception as error:
                st.error(f"Document processing failed: {error}")


def render_usage_caption(usage: dict | None):
    """Display compact per-query token and cost metadata under an assistant message."""
    if not usage or not usage.get("llm_called"):
        return
    est_tag = " (est.)" if usage.get("estimated") else ""
    st.caption(
        f"Model: `{usage['model']}` · "
        f"Tokens: {usage['prompt_tokens']} in / {usage['completion_tokens']} out "
        f"({usage['total_tokens']} total){est_tag} · "
        f"Cost: **${usage['total_cost']:.6f}**"
    )


def summarize_chat_cost(messages: list[dict]) -> dict:
    """Aggregate LLM token counts and cost across all assistant replies in a chat."""
    queries = 0
    prompt_tokens = 0
    completion_tokens = 0
    total_cost = 0.0
    for msg in messages:
        usage = msg.get("usage")
        if msg.get("role") == "assistant" and usage and usage.get("llm_called"):
            queries += 1
            prompt_tokens += usage["prompt_tokens"]
            completion_tokens += usage["completion_tokens"]
            total_cost += usage["total_cost"]
    return {
        "queries": queries,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "total_cost": total_cost,
    }


def render_sources(sources: list[dict]):
    if not sources:
        return

    with st.expander("View sources"):
        for source in sources:
            citation = source["citation_id"]
            filename = source["source"]
            page = source.get("page")

            header = (
                f"**[{citation}] {filename}, page {page}**"
                if page is not None
                else f"**[{citation}] {filename}**"
            )
            st.markdown(header)

            for snippet in source.get("snippets", []):
                score = snippet.get("similarity_score")
                text = snippet.get("text", "").strip()
                with st.container(border=True):
                    if score is not None:
                        st.caption(f"Similarity: {score:.3f}")
                    if text:
                        st.write(text)


inject_responsive_styles()

# Validate API key and initialize shared cached resources.
api_key = get_config_value("GROQ_API_KEY")
default_model = get_config_value("GROQ_MODEL", get_groq_model())

if not api_key or api_key == "gsk_your_actual_key_here":
    st.error(
        "GROQ_API_KEY is missing. Add it to your .env file, environment variables, "
        "or Streamlit Community Cloud Secrets."
    )
    st.stop()

try:
    embedding_model = get_cached_embedding_model()
    groq_client = get_cached_groq_client(api_key)
except Exception as error:
    st.error(f"Could not initialize RAG resources: {error}")
    st.stop()

init_session_state()
active_chat_id = st.session_state.active_chat_id
active_chat = st.session_state.chats[active_chat_id]
has_index = active_chat["index"] is not None
active_model = default_model

# Sidebar: chats, indexed files, and actions.
with st.sidebar:
    st.header("Chats")

    if st.button("➕ New Chat", key="sidebar_new_chat", use_container_width=True, type="primary"):
        add_new_chat()
        st.rerun()

    for chat_id, chat_data in list(st.session_state.chats.items()):
        is_active = chat_id == active_chat_id
        raw_title = chat_data["title"]
        short_title = raw_title if len(raw_title) <= 26 else raw_title[:23] + "..."
        label = f"● {short_title}" if is_active else short_title

        if st.button(
            label,
            key=f"select_{chat_id}",
            use_container_width=True,
            type="secondary",
        ):
            st.session_state.active_chat_id = chat_id
            st.rerun()

    st.divider()
    st.header("Documents")

    if has_index:
        st.caption(
            f"**{len(active_chat['files'])} file(s)** · "
            f"{len(active_chat['metadata'])} chunks indexed"
        )
        for name in active_chat["files"]:
            st.write(f"- {name}")

        with st.expander("Replace documents"):
            render_uploader(active_chat_id, active_chat, embedding_model, location="sidebar")
    else:
        st.caption("Upload PDF or TXT files in the main panel to start this chat.")

    prev_index_files, prev_chunk_count = get_previous_index_info()
    saved_docs = list_saved_documents()

    if prev_index_files or saved_docs:
        st.divider()
        st.header("Previous Processed Files")

        if prev_index_files:
            summary = format_chat_title(prev_index_files)
            st.caption(f"Last index: **{summary}** ({prev_chunk_count} chunks)")
            if st.button(
                "Load Previous Index",
                key=f"load_prev_index_{active_chat_id}",
                use_container_width=True,
            ):
                try:
                    if load_previous_index_into_chat(active_chat):
                        st.rerun()
                    else:
                        st.error("Previous index is empty.")
                except Exception as error:
                    st.error(f"Could not load previous index: {error}")

        if saved_docs:
            with st.expander("Select from data/documents/"):
                selected_saved = st.multiselect(
                    "Saved files",
                    options=saved_docs,
                    key=f"saved_select_{active_chat_id}",
                    label_visibility="collapsed",
                )
                if st.button(
                    "Process Selected",
                    key=f"process_saved_{active_chat_id}",
                    use_container_width=True,
                    disabled=not selected_saved,
                ):
                    with st.spinner("Processing saved documents..."):
                        try:
                            processed, count = process_saved_documents_into_chat(
                                selected_saved, active_chat, embedding_model
                            )
                            if not processed:
                                st.error("No readable text found in selected files.")
                            else:
                                st.rerun()
                        except Exception as error:
                            st.error(f"Processing failed: {error}")

    st.divider()
    with st.expander("Model & Token Cost", expanded=False):
        model_options = list(MODEL_PRICING_PER_1M.keys())
        if default_model not in model_options:
            model_options.insert(0, default_model)
        active_model = st.selectbox(
            "LLM Model",
            options=model_options,
            index=model_options.index(default_model),
            key="selected_llm_model",
        )
        default_in_rate, default_out_rate = get_default_model_pricing(active_model)
        input_rate_per_1m = st.number_input(
            "Input cost ($ / 1M tokens)",
            min_value=0.0,
            value=default_in_rate,
            step=0.01,
            format="%.4f",
            key=f"in_rate_{active_model}",
        )
        output_rate_per_1m = st.number_input(
            "Output cost ($ / 1M tokens)",
            min_value=0.0,
            value=default_out_rate,
            step=0.01,
            format="%.4f",
            key=f"out_rate_{active_model}",
        )
        st.caption(
            f"Per token: In `${input_rate_per_1m / 1_000_000:.8f}` · "
            f"Out `${output_rate_per_1m / 1_000_000:.8f}`"
        )

    chat_totals = summarize_chat_cost(active_chat["messages"])
    st.caption(
        f"**Chat cost:** `${chat_totals['total_cost']:.6f}` · "
        f"{chat_totals['total_tokens']} tokens ({chat_totals['queries']} LLM queries)"
    )

    st.divider()
    col_clear, col_delete = st.columns(2)
    with col_clear:
        if st.button("Clear Chat", use_container_width=True):
            active_chat["messages"] = []
            st.rerun()
    with col_delete:
        if st.button("Delete Chat", use_container_width=True):
            del st.session_state.chats[active_chat_id]
            if not st.session_state.chats:
                add_new_chat()
            else:
                st.session_state.active_chat_id = next(iter(st.session_state.chats))
            st.rerun()

# Responsive main header with quick New Chat button.
header_col, action_col = st.columns([4, 1], vertical_alignment="center")
with header_col:
    st.title("Document Q&A Assistant")
    st.caption(
        f"**{active_chat['title']}** · Model: `{active_model}`"
    )
with action_col:
    if st.button("➕ New Chat", key="header_new_chat", use_container_width=True):
        add_new_chat()
        st.rerun()

# Onboarding upload card directly in main area (friendly on mobile).
if not has_index:
    with st.container(border=True):
        st.subheader("Upload documents for this chat")
        st.caption("Upload one or more PDF or TXT files, then click **Process Documents**.")
        render_uploader(active_chat_id, active_chat, embedding_model, location="main")

# Chat message history.
for message in active_chat["messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            render_sources(message["sources"])
        if message.get("usage"):
            render_usage_caption(message["usage"])

question = st.chat_input(
    (
        "Ask a question about your uploaded documents..."
        if has_index
        else "Upload and process a document first to start chatting..."
    ),
    disabled=not has_index,
)

if question and has_index:
    active_chat["messages"].append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            small_talk = get_conversational_reply(
                question, files=active_chat["files"]
            )
            if small_talk is not None:
                st.markdown(small_talk)
                active_chat["messages"].append({
                    "role": "assistant",
                    "content": small_talk,
                    "sources": [],
                })
            else:
                with st.spinner("Searching documents..."):
                    evidence = retrieve_evidence(
                        question,
                        active_chat["index"],
                        active_chat["metadata"],
                        embedding_model,
                    )
                    _, candidate_sources = build_context_and_sources(evidence)

                usage_info = {}
                answer = st.write_stream(
                    generate_answer_stream(
                        question,
                        evidence,
                        groq_client,
                        model_name=active_model,
                        usage_out=usage_info,
                    )
                )
                answer_text = (answer or "").strip()
                cited_sources = extract_cited_sources(answer_text, candidate_sources)

                cost_usage = None
                if usage_info.get("llm_called"):
                    cost_info = calculate_cost(
                        usage_info["prompt_tokens"],
                        usage_info["completion_tokens"],
                        input_rate_per_1m,
                        output_rate_per_1m,
                    )
                    cost_usage = {
                        **cost_info,
                        "model": usage_info["model"],
                        "estimated": usage_info["estimated"],
                        "llm_called": True,
                    }

                render_sources(cited_sources)
                render_usage_caption(cost_usage)

                active_chat["messages"].append({
                    "role": "assistant",
                    "content": answer_text,
                    "sources": cited_sources,
                    "usage": cost_usage,
                })

        except Exception as error:
            st.error(f"Something went wrong: {error}")
