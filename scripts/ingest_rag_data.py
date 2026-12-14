"""
RAG Ingestion Pipeline for EEG-ADK Multi-Agent System

This script parses and ingests various document formats (scientific articles, textbooks,
and Python API documentation) into ChromaDB collections. It implements layout-aware chunking
via Docling (with standard text fallback), summary generation, and hierarchical indexing
(ParentDocumentRetriever) for API reference docs.
"""

import os
import sys
import uuid
import argparse
import logging
import hashlib
import time

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
try:
    from langchain.storage import LocalFileStore, create_kv_docstore
except ModuleNotFoundError:
    from langchain_classic.storage import LocalFileStore, create_kv_docstore
try:
    from langchain.retrievers import ParentDocumentRetriever
except ModuleNotFoundError:
    from langchain_classic.retrievers import ParentDocumentRetriever
from langchain_core.prompts import PromptTemplate
from src.agents.llm_factory import get_llm, get_embeddings
from src.utils.llm_output import normalize_llm_text
from src.utils.logging_config import setup_logging
from src import config

logger = logging.getLogger("eeg_agent.ingest")


def load_pdf_fallback(pdf_path: str) -> list[Document]:
    """Load a PDF file page-by-page via pypdf into LangChain Documents."""
    reader = PdfReader(pdf_path)
    docs: list[Document] = []
    for idx, page in enumerate(reader.pages):
        docs.append(
            Document(
                page_content=page.extract_text() or "",
                metadata={"source": pdf_path, "page": idx},
            )
        )
    return docs


def _delete_stale_pdf_chunks(vector_store, pdf_path: str, file_basename: str) -> None:
    """Remove previously indexed chunks for `pdf_path` before force re-ingestion."""
    try:
        existing = vector_store.get(where={"source": pdf_path})
        stale_ids = existing.get("ids") or []
        if stale_ids:
            vector_store.delete(ids=stale_ids)
    except Exception as e:
        logger.debug("Skipping stale chunk cleanup for %s: %s", file_basename, e)


def _load_text_docs(base_dir: str, suffixes: tuple[str, ...]) -> list[Document]:
    """Recursively load UTF-8 text files matching suffixes into LangChain Documents."""
    docs: list[Document] = []
    for root, _, files in os.walk(base_dir):
        for fname in sorted(files):
            if fname.lower().endswith(suffixes):
                full_path = os.path.join(root, fname)
                with open(full_path, "r", encoding="utf-8", errors="replace") as f:
                    docs.append(Document(page_content=f.read(), metadata={"source": full_path}))
    return docs

def generate_summary(doc_text: str, llm) -> str:
    """
    Generate a concise summary of methods and parameters in the document using an LLM.

    Args:
        doc_text (str): The text content to summarize.
        llm: The initialized language model instance.

    Returns:
        str: The generated text summary.
    """
    prompt = PromptTemplate.from_template(
        "Please provide a concise but comprehensive summary of the methodologies, parameters, and key findings in the following scientific paper excerpt:\n\n{text}\n\nSummary:"
    )
    chain = prompt | llm
    
    # To avoid context limits, we just summarize the configured character threshold
    max_chars = int(config.get_val("ingestion.articles.summary_max_chars"))
    summary = chain.invoke({"text": doc_text[:max_chars]})
    content = summary.content
    if isinstance(content, list):
        extracted = []
        for part in content:
            if isinstance(part, dict):
                if str(part.get("type", "")).lower() in {"thinking", "reasoning", "thought"}:
                    continue
                if "text" in part:
                    extracted.append(str(part["text"]))
            elif isinstance(part, str):
                extracted.append(part)
            elif hasattr(part, "text"):
                extracted.append(str(part.text))
        return normalize_llm_text("".join(extracted))
    return normalize_llm_text(content)


def ingest_scientific_papers(articles_dir, db_dir, embeddings, llm, force=False):
    """
    Ingest scientific papers into the neuroimage_methods Chroma collection.

    Attempts to use Docling layout-aware chunking for paragraph and section level splits,
    generating an LLM summary of the article's methodologies, and falls back to standard
    PyPDFLoader + RecursiveCharacterTextSplitter on parser failure.

    Args:
        articles_dir (str): Directory containing scientific paper PDFs.
        db_dir (str): Directory where the ChromaDB files are persisted.
        embeddings: The embedding model instance.
        llm: The language model instance (used for generating paper summaries).
        force (bool): If True, re-ingest already processed papers. Defaults to False.
    """
    logger.info("Processing Scientific Papers (PDF)...")
    if not os.path.exists(articles_dir):
        logger.warning("Articles directory '%s' does not exist.", articles_dir)
        return
        
    pdf_files = sorted(
        os.path.join(articles_dir, f)
        for f in os.listdir(articles_dir)
        if f.lower().endswith(".pdf")
    )
    
    if not pdf_files:
        logger.info("No PDF files found in articles/.")
        return

    vector_store = Chroma(
        collection_name="neuroimage_methods",
        embedding_function=embeddings,
        persist_directory=db_dir
    )

    for pdf_path in pdf_files:
        file_basename = os.path.basename(pdf_path)
        
        # Check if already ingested to support incremental ingestion
        if not force:
            res = vector_store.get(ids=[f"{file_basename}_chunk_0"])
            if res and res.get('ids'):
                logger.info("Skipping %s (already ingested).", file_basename)
                continue

        logger.info("Ingesting %s with Layout-Aware Chunking...", file_basename)
        
        chunks = []
        article_title = os.path.splitext(file_basename)[0].replace("_", " ")
        
        # Try layout-aware chunking using Docling
        try:
            logger.info("Attempting layout-aware parsing with Docling for %s...", file_basename)
            from docling.document_converter import DocumentConverter
            from docling.chunking import HybridChunker
            from langchain_core.documents import Document

            converter = DocumentConverter()
            result = converter.convert(pdf_path)
            doc = result.document

            docling_max_tokens = int(config.get_val("ingestion.articles.docling_max_tokens") or 512)
            # HybridChunker splits by tokenizer tokens rather than raw character length
            chunker = HybridChunker(max_tokens=docling_max_tokens)
            doc_chunks = list(chunker.chunk(doc))

            logger.info("Docling parsed and generated %d chunks.", len(doc_chunks))

            for chunk in doc_chunks:
                # Extract headings path
                headings = chunk.meta.headings
                heading_context = " > ".join(headings) if headings else ""
                
                # Extract page numbers from provenance
                page_numbers = set()
                if hasattr(chunk.meta, "doc_items") and chunk.meta.doc_items:
                    for item in chunk.meta.doc_items:
                        if hasattr(item, "prov") and item.prov:
                            for prov in item.prov:
                                if hasattr(prov, "page_no"):
                                    page_numbers.add(prov.page_no)
                                elif isinstance(prov, dict) and "page_no" in prov:
                                    page_numbers.add(prov["page_no"])

                sorted_pages = sorted(list(page_numbers))
                page_context = f"Pages: {', '.join(map(str, sorted_pages))}" if sorted_pages else ""

                # Construct prepended context info
                context_lines = [f"Article: {article_title}"]
                if heading_context:
                    context_lines.append(f"Section: {heading_context}")
                if page_context:
                    context_lines.append(page_context)

                prefix = "\n".join(context_lines) + "\n\n"
                full_text = prefix + chunk.text

                metadata = {
                    "source": pdf_path,
                    "source_type": "Scientific Paper",
                    "headings": heading_context,
                    "page_numbers": ", ".join(map(str, sorted_pages)) if sorted_pages else ""
                }
                chunks.append(Document(page_content=full_text, metadata=metadata))

        except Exception as docling_err:
            logger.warning(
                "Docling processing failed or was not fully completed for article %s. "
                "Falling back to PyPDFLoader + RecursiveCharacterTextSplitter. Error: %s",
                file_basename, docling_err, exc_info=True
            )
            chunks = []  # reset and fall back

        # Fallback to standard PDF loading if docling failed or returned no chunks
        if not chunks:
            try:
                logger.info("Running fallback PDF loader for %s...", file_basename)
                docs = load_pdf_fallback(pdf_path)
                chunk_size = int(config.get_val("ingestion.articles.chunk_size"))
                chunk_overlap = int(config.get_val("ingestion.articles.chunk_overlap"))
                splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
                chunks = splitter.split_documents(docs)
                
                # Apply standard article metadata
                for chunk in chunks:
                    chunk.metadata['source_type'] = 'Scientific Paper'
            except Exception as fallback_err:
                logger.error("Fallback loader also failed for article %s: %s", pdf_path, fallback_err)
                continue

        if not chunks:
            continue
            
        # Generate Global Summary from the full text of all chunks
        full_text = "\n".join([c.page_content for c in chunks])
        logger.info("Generating Methods Summary using LLM for %s...", file_basename)
        try:
            summary = generate_summary(full_text, llm)
        except Exception as e:
            logger.warning("Failed to generate summary: %s", e)
            summary = "Summary unavailable."
            
        # Inject global summary metadata into every chunk
        for chunk in chunks:
            chunk.metadata['global_summary'] = summary
            
        # Assign deterministic IDs to prevent duplicates
        ids = [f"{file_basename}_chunk_{i}" for i in range(len(chunks))]
        if force:
            _delete_stale_pdf_chunks(vector_store, pdf_path, file_basename)
        
        # Batch and add to vectorstore with retry logic to avoid rate limits
        batch_size = 200
        for start_idx in range(0, len(chunks), batch_size):
            end_idx = min(start_idx + batch_size, len(chunks))
            batch_chunks = chunks[start_idx:end_idx]
            batch_ids = ids[start_idx:end_idx]
            
            max_retries = 5
            for attempt in range(max_retries):
                try:
                    vector_store.add_documents(batch_chunks, ids=batch_ids)
                    break
                except Exception as e:
                    if "RESOURCE_EXHAUSTED" in str(e) or "429" in str(e):
                        if attempt == max_retries - 1:
                            raise e
                        sleep_time = 45
                        logger.warning(
                            "Rate limit hit (429 RESOURCE_EXHAUSTED). Sleeping for %d seconds before retry (Attempt %d/%d)...",
                            sleep_time, attempt + 1, max_retries
                        )
                        time.sleep(sleep_time)
                    else:
                        raise e
            if end_idx < len(chunks):
                time.sleep(2)
        logger.info("Successfully added %d chunks for %s.", len(chunks), file_basename)


def ingest_books(books_dir, db_dir, embeddings, force=False):
    """
    Ingest textbook reference materials into the neuroimage_methods Chroma collection.

    Splits PDF book documents at section boundaries using Docling layout-aware parsing,
    with a fallback to standard PyPDFLoader + RecursiveCharacterTextSplitter.

    Args:
        books_dir (str): Directory containing reference book PDFs.
        db_dir (str): Directory where the ChromaDB files are persisted.
        embeddings: The embedding model instance.
        force (bool): If True, re-ingest already processed books. Defaults to False.
    """
    logger.info("Processing Books (PDF)...")
    if not os.path.exists(books_dir):
        logger.warning("Books directory '%s' does not exist.", books_dir)
        return
        
    pdf_files = sorted(
        os.path.join(books_dir, f)
        for f in os.listdir(books_dir)
        if f.lower().endswith(".pdf")
    )
    
    if not pdf_files:
        logger.info("No book PDF files found in books/.")
        return

    vector_store = Chroma(
        collection_name="neuroimage_methods",
        embedding_function=embeddings,
        persist_directory=db_dir
    )

    for pdf_path in pdf_files:
        file_basename = os.path.basename(pdf_path)
        
        # Check if already ingested to support incremental ingestion
        if not force:
            res = vector_store.get(ids=[f"{file_basename}_chunk_0"])
            if res and res.get('ids'):
                logger.info("Skipping book %s (already ingested).", file_basename)
                continue

        logger.info("Ingesting book %s...", file_basename)
        
        chunks = []
        book_title = os.path.splitext(file_basename)[0].replace("_", " ")
        global_summary = f"Reference textbook: {book_title}"
        
        # Try layout-aware chunking using Docling
        try:
            logger.info("Attempting layout-aware parsing with Docling for %s...", file_basename)
            from docling.document_converter import DocumentConverter
            from docling.chunking import HybridChunker
            from langchain_core.documents import Document

            converter = DocumentConverter()
            result = converter.convert(pdf_path)
            doc = result.document

            docling_max_tokens = int(config.get_val("ingestion.books.docling_max_tokens") or 512)
            # HybridChunker splits by tokenizer tokens rather than raw character length
            chunker = HybridChunker(max_tokens=docling_max_tokens)
            doc_chunks = list(chunker.chunk(doc))

            logger.info("Docling parsed and generated %d chunks.", len(doc_chunks))

            for chunk in doc_chunks:
                # Extract headings path
                headings = chunk.meta.headings
                heading_context = " > ".join(headings) if headings else ""
                
                # Extract page numbers from provenance
                page_numbers = set()
                if hasattr(chunk.meta, "doc_items") and chunk.meta.doc_items:
                    for item in chunk.meta.doc_items:
                        if hasattr(item, "prov") and item.prov:
                            for prov in item.prov:
                                if hasattr(prov, "page_no"):
                                    page_numbers.add(prov.page_no)
                                elif isinstance(prov, dict) and "page_no" in prov:
                                    page_numbers.add(prov["page_no"])

                sorted_pages = sorted(list(page_numbers))
                page_context = f"Pages: {', '.join(map(str, sorted_pages))}" if sorted_pages else ""

                # Construct prepended context info
                context_lines = [f"Book: {book_title}"]
                if heading_context:
                    context_lines.append(f"Section: {heading_context}")
                if page_context:
                    context_lines.append(page_context)

                prefix = "\n".join(context_lines) + "\n\n"
                full_text = prefix + chunk.text

                metadata = {
                    "source": pdf_path,
                    "source_type": "Book",
                    "headings": heading_context,
                    "page_numbers": ", ".join(map(str, sorted_pages)) if sorted_pages else "",
                    "global_summary": global_summary
                }
                chunks.append(Document(page_content=full_text, metadata=metadata))

        except Exception as docling_err:
            logger.warning(
                "Docling processing failed or was not fully completed for %s. "
                "Falling back to PyPDFLoader + RecursiveCharacterTextSplitter. Error: %s",
                file_basename, docling_err, exc_info=True
            )
            chunks = []  # reset and fall back

        # Fallback to standard PDF loading if docling failed or returned no chunks
        if not chunks:
            try:
                logger.info("Running fallback PDF loader for %s...", file_basename)
                docs = load_pdf_fallback(pdf_path)
                chunk_size = int(config.get_val("ingestion.books.chunk_size"))
                chunk_overlap = int(config.get_val("ingestion.books.chunk_overlap"))
                splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
                chunks = splitter.split_documents(docs)
                
                # Apply standard book metadata injection for fallback
                for chunk in chunks:
                    chunk.metadata['global_summary'] = global_summary
                    chunk.metadata['source_type'] = 'Book'
            except Exception as fallback_err:
                logger.error("Fallback loader also failed for book %s: %s", pdf_path, fallback_err)
                continue

        if not chunks:
            continue

        # Assign deterministic IDs to prevent duplicates
        ids = [f"{file_basename}_chunk_{i}" for i in range(len(chunks))]
        if force:
            _delete_stale_pdf_chunks(vector_store, pdf_path, file_basename)
        
        # Batch and add to vectorstore with retry logic to avoid rate limits
        batch_size = 200
        for start_idx in range(0, len(chunks), batch_size):
            end_idx = min(start_idx + batch_size, len(chunks))
            batch_chunks = chunks[start_idx:end_idx]
            batch_ids = ids[start_idx:end_idx]
            
            max_retries = 5
            for attempt in range(max_retries):
                try:
                    vector_store.add_documents(batch_chunks, ids=batch_ids)
                    break
                except Exception as e:
                    if "RESOURCE_EXHAUSTED" in str(e) or "429" in str(e):
                        if attempt == max_retries - 1:
                            raise e
                        sleep_time = 45
                        logger.warning(
                            "Rate limit hit (429 RESOURCE_EXHAUSTED). Sleeping for %d seconds before retry (Attempt %d/%d)...",
                            sleep_time, attempt + 1, max_retries
                        )
                        time.sleep(sleep_time)
                    else:
                        raise e
            if end_idx < len(chunks):
                time.sleep(2)
        logger.info("Successfully added %d chunks for book %s.", len(chunks), file_basename)



def ingest_api_docs(api_docs_dir, db_dir, embeddings, force=False):
    """
    Ingest Python API documentation using a hierarchical (Parent-Child) indexing strategy.

    Splits scraped API documentation pages (TXT/MD) into parent and child chunks. Only the
    child chunks are embedded in the neuroimage_api Chroma collection, while the full parent
    chunks are stored in a local key-value document store.

    Args:
        api_docs_dir (str): Directory containing text/markdown documentation files.
        db_dir (str): Directory where the ChromaDB files are persisted.
        embeddings: The embedding model instance.
        force (bool): If True, re-ingest already processed API documents. Defaults to False.
    """
    logger.info("Processing API Documentation (TXT/MD)...")
    if not os.path.exists(api_docs_dir):
        logger.warning("API docs directory '%s' does not exist.", api_docs_dir)
        return
        
    docs = _load_text_docs(api_docs_dir, (".txt", ".md"))
    
    if not docs:
        logger.info("No TXT/MD files found in mne_python_docs/.")
        return
        
    logger.info("Found %d API documentation files. Initializing parent document splitting...", len(docs))
    
    # Hierarchical indexing splitters from config
    parent_size = int(config.get_val("ingestion.api_docs.parent_chunk_size"))
    parent_overlap = int(config.get_val("ingestion.api_docs.parent_chunk_overlap"))
    child_size = int(config.get_val("ingestion.api_docs.child_chunk_size"))
    child_overlap = int(config.get_val("ingestion.api_docs.child_chunk_overlap"))

    parent_splitter = RecursiveCharacterTextSplitter(chunk_size=parent_size, chunk_overlap=parent_overlap)
    child_splitter = RecursiveCharacterTextSplitter(chunk_size=child_size, chunk_overlap=child_overlap)
    
    # Pre-split into parent documents to assign deterministic chunk-level IDs
    parent_docs = parent_splitter.split_documents(docs)
    logger.info("Split %d files into %d parent documents.", len(docs), len(parent_docs))
    
    vectorstore = Chroma(
        collection_name="neuroimage_api",
        embedding_function=embeddings,
        persist_directory=db_dir
    )
    
    store_dir = os.path.join(db_dir, "docstore")
    os.makedirs(store_dir, exist_ok=True)
    fs = LocalFileStore(store_dir)
    store = create_kv_docstore(fs)
    
    # We pass parent_splitter=None because we already split them manually
    retriever = ParentDocumentRetriever(
        vectorstore=vectorstore,
        docstore=store,
        child_splitter=child_splitter,
        parent_splitter=None,
    )
    
    # Generate deterministic parent IDs based on filename and content hash
    ids = []
    filtered_docs = []
    for doc in parent_docs:
        source_path = doc.metadata.get('source', '')
        if not source_path:
            continue
        file_basename = os.path.basename(source_path)
        
        # Generate stable content hash
        content_hash = hashlib.md5(doc.page_content.encode('utf-8')).hexdigest()[:12]
        parent_id = f"api_parent_{file_basename}_{content_hash}"
        
        # Check if already present in docstore to support incremental ingestion
        if not force:
            values = store.mget([parent_id])
            if values and values[0] is not None:
                logger.debug("Skipping parent document chunk %s (already ingested).", parent_id)
                continue
                
        ids.append(parent_id)
        filtered_docs.append(doc)

    if filtered_docs:
        logger.info("Ingesting %d new parent document chunks in batches...", len(filtered_docs))
        # Use an optimized batch size (200) and sleep 2 seconds to avoid rate limits while remaining fast
        batch_size = 200
        for start_idx in range(0, len(filtered_docs), batch_size):
            end_idx = min(start_idx + batch_size, len(filtered_docs))
            batch_docs = filtered_docs[start_idx:end_idx]
            batch_ids = ids[start_idx:end_idx]
            logger.info("Ingesting parent documents batch [%d-%d/%d]...", start_idx, end_idx, len(filtered_docs))
            
            # Wrap in retry loop to handle 429 RESOURCE_EXHAUSTED errors
            max_retries = 5
            for attempt in range(max_retries):
                try:
                    retriever.add_documents(batch_docs, ids=batch_ids)
                    break
                except Exception as e:
                    if "RESOURCE_EXHAUSTED" in str(e) or "429" in str(e):
                        if attempt == max_retries - 1:
                            raise e
                        sleep_time = 45
                        logger.warning(
                            "Rate limit hit (429 RESOURCE_EXHAUSTED). Sleeping for %d seconds before retry (Attempt %d/%d)...",
                            sleep_time, attempt + 1, max_retries
                        )
                        time.sleep(sleep_time)
                    else:
                        raise e
            
            # Sleep if there are more batches remaining to stay well within the Rate Limits
            if end_idx < len(filtered_docs):
                logger.info("Sleeping for 2 seconds to avoid API rate limits...")
                time.sleep(2)
        logger.info("Successfully added %d new API document chunks using Hierarchical Indexing.", len(filtered_docs))
    else:
        logger.info("All API documents are already ingested.")


def main():
    """
    Main entry point for the RAG ingestion pipeline.

    Loads environment variables, initializes LLMs/embeddings, parses command line flags,
    and runs document ingestion for the specified categories.
    """
    load_dotenv(override=True)
    setup_logging()
    
    parser = argparse.ArgumentParser(description="Ingest RAG documents into ChromaDB.")
    parser.add_argument(
        "--category",
        choices=["all", "articles", "books", "api"],
        default="all",
        help="Specify the category of documents to ingest (default: all)"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-ingestion of already processed documents"
    )
    args = parser.parse_args()
    
    docs_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "rag_docs"))
    env_chroma = os.environ.get("CHROMA_DATA_DIR", "").strip()
    db_dir = (
        os.path.abspath(env_chroma)
        if env_chroma
        else os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "chroma_data"))
    )
    
    articles_dir = os.path.join(docs_dir, "articles")
    books_dir = os.path.join(docs_dir, "books")
    api_docs_dir = os.path.join(docs_dir, "mne_python_docs")
    
    # Create subdirectories if they don't exist
    for d in [docs_dir, articles_dir, books_dir, api_docs_dir]:
        if not os.path.exists(d):
            os.makedirs(d)
            logger.info("Created directory %s.", d)
        
    logger.info("Initializing Embedding Model...")
    embeddings = get_embeddings()
    
    # 1. Scientific Papers (Layout Chunking + Summaries)
    if args.category in ["all", "articles"]:
        logger.info("Initializing LLM for article summarization...")
        llm = get_llm(agent_type="text")
        ingest_scientific_papers(articles_dir, db_dir, embeddings, llm, force=args.force)
    
    # 2. Books (Recursive Chunking)
    if args.category in ["all", "books"]:
        ingest_books(books_dir, db_dir, embeddings, force=args.force)
    
    # 3. API Documentation (Hierarchical Indexing)
    if args.category in ["all", "api"]:
        ingest_api_docs(api_docs_dir, db_dir, embeddings, force=args.force)
    
    logger.info("Successfully populated Dual-Strategy RAG Database at %s", db_dir)

if __name__ == "__main__":
    main()
