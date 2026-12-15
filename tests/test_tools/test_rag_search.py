"""Tests for RAG client caching and target validation in src.tools.rag_search."""

from unittest.mock import MagicMock, patch
from langchain_core.documents import Document

import src.tools.rag_search as rag_mod
from src.tools.rag_search import clear_rag_cache, scientific_rag


def test_scientific_rag_caches_clients_across_queries(monkeypatch):
    clear_rag_cache()
    try:
        mock_embeddings = MagicMock()
        mock_methods_store = MagicMock()
        mock_methods_store.similarity_search.return_value = [
            Document(page_content="Filter 0.1-30 Hz.", metadata={"global_summary": "ERP paper"})
        ]
        mock_api_store = MagicMock()

        with patch("src.tools.rag_search.get_embeddings", return_value=mock_embeddings) as mock_get_emb, \
             patch("src.tools.rag_search.Chroma", side_effect=[mock_methods_store, mock_api_store]) as mock_chroma, \
             patch("os.path.exists", return_value=False):
            res1 = scientific_rag.invoke({"query": "bandpass", "target": "methods"})
            res2 = scientific_rag.invoke({"query": "notch", "target": "methods"})

        assert "Filter 0.1-30 Hz." in res1
        assert "Filter 0.1-30 Hz." in res2
        mock_get_emb.assert_called_once()
        assert mock_chroma.call_count == 2
    finally:
        clear_rag_cache()


def test_scientific_rag_normalizes_all_and_invalid_targets():
    clear_rag_cache()
    try:
        mock_methods_store = MagicMock()
        mock_methods_store.similarity_search.return_value = [
            Document(page_content="Method doc.", metadata={"global_summary": "Summary"})
        ]
        mock_retriever = MagicMock()
        mock_retriever.invoke.return_value = [Document(page_content="API doc.")]

        fake_resources = {
            "embeddings": MagicMock(),
            "methods_store": mock_methods_store,
            "api_vectorstore": MagicMock(),
            "api_retriever": mock_retriever,
        }
        with patch("src.tools.rag_search._get_rag_resources", return_value=fake_resources):
            res_all = scientific_rag.invoke({"query": "epochs", "target": "all"})
            res_bad = scientific_rag.invoke({"query": "epochs", "target": "unknown_target"})

        for res in (res_all, res_bad):
            assert "=== Scientific Methods Findings ===" in res
            assert "=== MNE-Python API Documentation ===" in res
    finally:
        clear_rag_cache()


def test_scientific_rag_honors_chroma_data_dir_env(tmp_path, monkeypatch):
    clear_rag_cache()
    custom_chroma = tmp_path / "custom_chroma"
    monkeypatch.setenv("CHROMA_DATA_DIR", str(custom_chroma))
    try:
        with patch("src.tools.rag_search._get_rag_resources") as mock_get_res:
            mock_store = MagicMock()
            mock_store.similarity_search.return_value = []
            mock_get_res.return_value = {"methods_store": mock_store, "api_retriever": None}
            scientific_rag.invoke({"query": "bandpass", "target": "methods"})
        mock_get_res.assert_called_once_with(str(custom_chroma))
    finally:
        clear_rag_cache()


def test_scientific_rag_caps_oversized_parent_docs(monkeypatch):
    from types import SimpleNamespace
    clear_rag_cache()
    try:
        with patch("src.tools.rag_search._get_rag_resources") as mock_get_res:
            mock_store = MagicMock()
            mock_store.similarity_search.return_value = []
            mock_retriever = MagicMock()
            mock_retriever.invoke.return_value = [
                SimpleNamespace(page_content="DOC_" + ("B" * 12000)),
                SimpleNamespace(page_content="DOC2_" + ("C" * 12000)),
                SimpleNamespace(page_content="DOC3_" + ("D" * 12000)),
                SimpleNamespace(page_content="DOC4_" + ("E" * 12000)),
            ]
            mock_get_res.return_value = {"methods_store": mock_store, "api_retriever": mock_retriever}
            res = scientific_rag.invoke({"query": "mne.Epochs", "target": "api"})
        assert "truncated" in res
        assert len(res) <= 20200
    finally:
        clear_rag_cache()

