import os
import sys
import pytest
from unittest.mock import patch, MagicMock
from scripts.ingest_rag_data import ingest_scientific_papers

@patch("os.path.exists")
@patch("os.listdir")
@patch("scripts.ingest_rag_data.Chroma")
@patch("scripts.ingest_rag_data.generate_summary")
@patch("scripts.ingest_rag_data.config")
def test_ingest_scientific_papers_docling_success(mock_config, mock_summary, mock_chroma, mock_listdir, mock_exists):
    # Set up mocks
    mock_exists.return_value = True
    mock_listdir.return_value = ["article_1.pdf"]
    
    mock_vector_store = MagicMock()
    # Mock vectorstore.get() to return empty, indicating file needs ingestion
    mock_vector_store.get.return_value = {"ids": []}
    mock_chroma.return_value = mock_vector_store
    
    mock_summary.return_value = "Test Summary of Methods."
    
    # Mock config values
    mock_config.get_val.return_value = "1000"
    
    # Mock Docling conversion and HybridChunker
    mock_converter = MagicMock()
    mock_result = MagicMock()
    mock_doc = MagicMock()
    mock_result.document = mock_doc
    mock_converter.convert.return_value = mock_result
    
    mock_chunker = MagicMock()
    mock_chunk = MagicMock()
    mock_chunk.text = "This is the text of chunk 1"
    
    # Mock headings and provenance inside chunk metadata
    mock_meta = MagicMock()
    mock_meta.headings = ["Introduction"]
    
    # Mock doc_items/provenance
    mock_item = MagicMock()
    mock_prov = MagicMock()
    mock_prov.page_no = 2
    mock_item.prov = [mock_prov]
    mock_meta.doc_items = [mock_item]
    
    mock_chunk.meta = mock_meta
    mock_chunker.chunk.return_value = [mock_chunk]
    
    mock_doc_conv_mod = MagicMock()
    mock_doc_conv_mod.DocumentConverter.return_value = mock_converter
    mock_chunking_mod = MagicMock()
    mock_chunking_mod.HybridChunker.return_value = mock_chunker

    with patch.dict(sys.modules, {
        "docling": MagicMock(),
        "docling.document_converter": mock_doc_conv_mod,
        "docling.chunking": mock_chunking_mod,
    }):
         
        # Run ingestion
        ingest_scientific_papers(
            articles_dir="/data/articles",
            db_dir="/data/chroma",
            embeddings=MagicMock(),
            llm=MagicMock(),
            force=False
        )
        
    # Verify that Docling convert was called
    mock_converter.convert.assert_called_once_with("/data/articles/article_1.pdf")
    
    # Verify that vector_store.add_documents was called with the document containing headings and summary metadata
    assert mock_vector_store.add_documents.called
    added_docs = mock_vector_store.add_documents.call_args[0][0]
    assert len(added_docs) == 1
    assert "Article: article 1" in added_docs[0].page_content
    assert "Section: Introduction" in added_docs[0].page_content
    assert "Pages: 2" in added_docs[0].page_content
    assert added_docs[0].metadata["global_summary"] == "Test Summary of Methods."
    assert added_docs[0].metadata["source_type"] == "Scientific Paper"


@patch("os.path.exists")
@patch("os.listdir")
@patch("scripts.ingest_rag_data.Chroma")
@patch("scripts.ingest_rag_data.generate_summary")
@patch("scripts.ingest_rag_data.config")
@patch("scripts.ingest_rag_data.load_pdf_fallback")
def test_ingest_scientific_papers_docling_fallback(mock_pdf_fallback, mock_config, mock_summary, mock_chroma, mock_listdir, mock_exists):
    # Set up mocks
    mock_exists.return_value = True
    mock_listdir.return_value = ["article_2.pdf"]
    
    mock_vector_store = MagicMock()
    mock_vector_store.get.return_value = {"ids": []}
    mock_chroma.return_value = mock_vector_store
    
    mock_summary.return_value = "Fallback Summary."
    mock_config.get_val.return_value = "1000"
    
    # Mock fallback PDF loader docs
    from langchain_core.documents import Document
    mock_pdf_fallback.return_value = [
        Document(page_content="This is fallback content.", metadata={"source": "/data/articles/article_2.pdf"})
    ]
    
    # Force docling to raise an error to trigger fallback
    mock_doc_conv_mod = MagicMock()
    mock_doc_conv_mod.DocumentConverter.side_effect = Exception("Docling crashed")

    with patch.dict(sys.modules, {
        "docling": MagicMock(),
        "docling.document_converter": mock_doc_conv_mod,
        "docling.chunking": MagicMock(),
    }):
        ingest_scientific_papers(
            articles_dir="/data/articles",
            db_dir="/data/chroma",
            embeddings=MagicMock(),
            llm=MagicMock(),
            force=False
        )
        
    # Verify fallback PDF Loader was called
    mock_pdf_fallback.assert_called_once_with("/data/articles/article_2.pdf")
    assert mock_vector_store.add_documents.called
    added_docs = mock_vector_store.add_documents.call_args[0][0]
    assert len(added_docs) > 0
    assert added_docs[0].metadata["global_summary"] == "Fallback Summary."
    assert added_docs[0].metadata["source_type"] == "Scientific Paper"


def test_ingest_main_skips_llm_for_books_and_api(monkeypatch, tmp_path):
    from scripts import ingest_rag_data

    monkeypatch.setenv("OPENAI_API_KEY", "")
    fake_script = tmp_path / "scripts" / "ingest_rag_data.py"
    fake_script.parent.mkdir()
    fake_script.write_text("# stub")

    with patch("scripts.ingest_rag_data.__file__", str(fake_script)), \
         patch("scripts.ingest_rag_data.get_llm") as mock_llm, \
         patch("scripts.ingest_rag_data.get_embeddings", return_value=MagicMock()), \
         patch("scripts.ingest_rag_data.ingest_api_docs") as mock_api, \
         patch.object(sys, "argv", ["ingest_rag_data.py", "--category", "api"]):
        ingest_rag_data.main()

    mock_llm.assert_not_called()
    mock_api.assert_called_once()


def test_generate_summary_strips_reasoning_tags():
    from scripts.ingest_rag_data import generate_summary

    mock_msg = MagicMock()
    mock_msg.content = "<think>internal deliberation</think>\nConcise ERP methods summary."
    mock_llm = MagicMock(return_value=mock_msg)

    summary = generate_summary("Paper methods text", mock_llm)
    assert summary == "Concise ERP methods summary."


@patch("os.path.exists", return_value=True)
@patch("os.listdir", return_value=["UPPER_PAPER.PDF"])
@patch("scripts.ingest_rag_data.Chroma")
@patch("scripts.ingest_rag_data.generate_summary", return_value="Summary")
@patch("scripts.ingest_rag_data.config")
@patch("scripts.ingest_rag_data.load_pdf_fallback")
def test_ingest_force_handles_uppercase_pdf_and_deletes_stale_chunks(
    mock_pdf_fallback, mock_config, mock_summary, mock_chroma, mock_listdir, mock_exists
):
    from langchain_core.documents import Document

    mock_config.get_val.return_value = "1000"
    mock_pdf_fallback.return_value = [
        Document(page_content="Short updated paper.", metadata={"source": "/data/articles/UPPER_PAPER.PDF"})
    ]
    mock_vector_store = MagicMock()
    mock_vector_store.get.return_value = {
        "ids": ["UPPER_PAPER.PDF_chunk_0", "UPPER_PAPER.PDF_chunk_1"]
    }
    mock_chroma.return_value = mock_vector_store

    with patch.dict(sys.modules, {"docling": None, "docling.document_converter": None}):
        ingest_scientific_papers(
            articles_dir="/data/articles",
            db_dir="/data/chroma",
            embeddings=MagicMock(),
            llm=MagicMock(),
            force=True,
        )

    mock_vector_store.get.assert_called_once_with(where={"source": "/data/articles/UPPER_PAPER.PDF"})
    mock_vector_store.delete.assert_called_once_with(
        ids=["UPPER_PAPER.PDF_chunk_0", "UPPER_PAPER.PDF_chunk_1"]
    )
    mock_vector_store.add_documents.assert_called_once()
