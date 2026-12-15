import logging
import os
import threading
from typing import Any

from langchain_chroma import Chroma
from langchain_core.tools import tool
from langchain_text_splitters import RecursiveCharacterTextSplitter

try:
    from langchain.storage import LocalFileStore, create_kv_docstore
except ModuleNotFoundError:
    from langchain_classic.storage import LocalFileStore, create_kv_docstore
try:
    from langchain.retrievers import ParentDocumentRetriever
except ModuleNotFoundError:
    from langchain_classic.retrievers import ParentDocumentRetriever

from src import config
from src.agents.llm_factory import get_embeddings

logger = logging.getLogger("eeg_agent.tools.rag_search")

MAX_RAG_DOC_CHARS = 6000
MAX_RAG_TOTAL_CHARS = 20000

_RAG_CACHE_LOCK = threading.Lock()
_RAG_CACHE: dict[tuple, dict[str, Any]] = {}


def clear_rag_cache() -> None:
    """Clear cached Chroma stores and embedding instances (intended for tests)."""
    with _RAG_CACHE_LOCK:
        _RAG_CACHE.clear()


def _normalize_target(target: str) -> str:
    """Normalize the RAG search target to 'methods', 'api', or 'both'."""
    t = (target or "both").strip().lower()
    if t == "all":
        return "both"
    if t not in {"methods", "api", "both"}:
        logger.warning("Invalid RAG target '%s'; defaulting to 'both'.", target)
        return "both"
    return t


def _get_rag_resources(db_dir: str) -> dict[str, Any]:
    """Return cached embeddings, Chroma stores, and ParentDocumentRetriever for `db_dir`."""
    store_dir = os.path.join(db_dir, "docstore")
    docstore_exists = os.path.exists(store_dir)
    cache_key = (
        os.path.abspath(db_dir),
        str(config.get_val("embedding_provider", "EMBEDDING_PROVIDER") or ""),
        str(config.get_val("embedding_model", "EMBEDDING_MODEL") or ""),
        docstore_exists,
    )

    with _RAG_CACHE_LOCK:
        cached = _RAG_CACHE.get(cache_key)
        if cached is not None:
            return cached

        embeddings = get_embeddings()
        methods_store = Chroma(
            collection_name="neuroimage_methods",
            embedding_function=embeddings,
            persist_directory=db_dir,
        )
        api_vectorstore = Chroma(
            collection_name="neuroimage_api",
            embedding_function=embeddings,
            persist_directory=db_dir,
        )

        api_retriever = None
        if docstore_exists:
            fs = LocalFileStore(store_dir)
            store = create_kv_docstore(fs)
            child_chunk_size = int(config.get_val("ingestion.api_docs.child_chunk_size"))
            child_chunk_overlap = int(config.get_val("ingestion.api_docs.child_chunk_overlap"))
            api_retriever = ParentDocumentRetriever(
                vectorstore=api_vectorstore,
                docstore=store,
                child_splitter=RecursiveCharacterTextSplitter(
                    chunk_size=child_chunk_size,
                    chunk_overlap=child_chunk_overlap,
                ),
                parent_splitter=None,
            )

        resources = {
            "embeddings": embeddings,
            "methods_store": methods_store,
            "api_vectorstore": api_vectorstore,
            "api_retriever": api_retriever,
        }
        _RAG_CACHE[cache_key] = resources
        return resources


@tool
def scientific_rag(query: str, paradigm: str = "", target: str = "both") -> str:
    """
    Search the offline Vector DB for standard EEG processing parameters and MNE API documentation.

    Args:
        query: The search query (e.g., "N400 bandpass filter", "mne.Epochs parameters")
        paradigm: Optional paradigm name (e.g., "P300", "N400") to narrow search context.
        target: Which knowledge base to search. Use "methods" for scientific papers/parameters,
                "api" for MNE-Python code/functions, or "both" (default).
    """
    normalized_target = _normalize_target(target)
    logger.info(
        "RAG search query received. target: %s, paradigm: %s, query: %s",
        normalized_target,
        paradigm,
        query,
    )
    try:
        env_chroma = os.environ.get("CHROMA_DATA_DIR", "").strip()
        if env_chroma:
            db_dir = os.path.abspath(env_chroma)
        else:
            db_dir = os.path.abspath(
                os.path.join(os.path.dirname(__file__), "..", "..", "chroma_data")
            )
        resources = _get_rag_resources(db_dir)

        search_query = f"{paradigm} {query}".strip()
        results_text = []

        # 1. Search Scientific Methods (Layout Chunked + Summaries)
        if normalized_target in {"methods", "both"}:
            logger.debug("Querying 'neuroimage_methods' collection for: %s", search_query)
            methods_k = int(config.get_val("retrieval.methods_k"))
            methods_results = resources["methods_store"].similarity_search(
                search_query, k=methods_k
            )
            logger.info("Found %d documents in methods collection.", len(methods_results))
            if methods_results:
                results_text.append("=== Scientific Methods Findings ===")
                for i, doc in enumerate(methods_results):
                    summary = doc.metadata.get("global_summary", "No summary available.")
                    excerpt = doc.page_content or ""
                    if len(excerpt) > MAX_RAG_DOC_CHARS:
                        excerpt = excerpt[:MAX_RAG_DOC_CHARS] + "\n... [truncated]"
                    results_text.append(
                        f"--- Document {i+1} ---\nGlobal Summary: {summary}\n"
                        f"Relevant Excerpt:\n{excerpt}\n"
                    )

        # 2. Search API Documentation (Parent-Child Hierarchical)
        if normalized_target in {"api", "both"}:
            logger.debug("Querying 'neuroimage_api' collection for: %s", search_query)
            retriever = resources.get("api_retriever")
            if retriever is not None:
                api_results = retriever.invoke(search_query)
                logger.info("Found %d parent documents in API collection.", len(api_results))
                # Since ParentDocumentRetriever returns full parent docs, limit to conserve context
                api_k = int(config.get_val("retrieval.api_k"))
                if api_results:
                    results_text.append("=== MNE-Python API Documentation ===")
                    for i, doc in enumerate(api_results[:api_k]):
                        doc_text = doc.page_content or ""
                        if len(doc_text) > MAX_RAG_DOC_CHARS:
                            doc_text = doc_text[:MAX_RAG_DOC_CHARS] + "\n... [truncated]"
                        results_text.append(
                            f"--- API Reference {i+1} ---\n{doc_text}\n"
                        )
            else:
                logger.warning(
                    "API docstore path does not exist: %s", os.path.join(db_dir, "docstore")
                )

        if not results_text:
            logger.info("No RAG results found matching the query.")
            return (
                "No relevant documents found in the Vector DB for this query. "
                "Proceed with standard heuristics or ask the user."
            )

        combined = "\n".join(results_text)
        if len(combined) > MAX_RAG_TOTAL_CHARS:
            combined = combined[:MAX_RAG_TOTAL_CHARS] + "\n... [truncated RAG output to fit context window]"
        return combined

    except Exception as e:
        logger.error("Error querying the Vector DB: %s", e, exc_info=True)
        return f"Error querying the Vector DB: {str(e)}. Proceed with standard heuristics."
