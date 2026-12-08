import pytest
from unittest.mock import patch, MagicMock
from src.tools.web_search import web_search


@patch("src.tools.web_search.DDGS")
def test_web_search_success(mock_ddgs_class):
    mock_ddgs = MagicMock()
    mock_ddgs.text.return_value = [
        {
            "title": "MNE Raw",
            "href": "https://mne.tools/stable/generated/mne.io.Raw.html",
            "body": "Raw data object.",
        }
    ]
    mock_ddgs_class.return_value.__enter__.return_value = mock_ddgs

    result = web_search.invoke({"query": "mne-python raw"})
    assert "MNE Raw" in result
    assert "https://mne.tools/stable/generated/mne.io.Raw.html" in result
    assert "Raw data object." in result
    mock_ddgs.text.assert_called_once_with("mne-python raw", max_results=5)


@patch("src.tools.web_search.DDGS")
def test_web_search_empty(mock_ddgs_class):
    mock_ddgs = MagicMock()
    mock_ddgs.text.return_value = []
    mock_ddgs_class.return_value.__enter__.return_value = mock_ddgs

    result = web_search.invoke({"query": "no results query"})
    assert result == "No web search results found."


@patch("src.tools.web_search.DDGS")
def test_web_search_failure(mock_ddgs_class):
    mock_ddgs = MagicMock()
    mock_ddgs.text.side_effect = Exception("Connection error")
    mock_ddgs_class.return_value.__enter__.return_value = mock_ddgs

    result = web_search.invoke({"query": "mne-python raw"})
    assert "Error executing web search" in result
    assert "Connection error" in result
