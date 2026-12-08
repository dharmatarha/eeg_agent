import logging
from langchain_core.tools import tool
from ddgs import DDGS

logger = logging.getLogger("eeg_agent.tools.web_search")

@tool
def web_search(query: str) -> str:
    """
    Search the web using DuckDuckGo to retrieve API documentation, function syntax,
    or coding examples for Python packages (e.g., pandas, scipy, scikit-learn, numpy, matplotlib, etc.)
    or to troubleshoot error tracebacks.
    
    Args:
        query: The search query (e.g., "sklearn.preprocessing.RobustScaler example", "pandas dataframe insert column").
    """
    logger.info("Web search query received: %s", query)
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=5) or [])
        logger.info("Web search complete.")
        if not results:
            return "No web search results found."
        formatted = []
        for item in results:
            title = str(item.get("title", "")).strip()
            href = str(item.get("href", "")).strip()
            body = str(item.get("body", "")).strip()
            formatted.append("\n".join(part for part in (title, href, body) if part))
        return "\n\n".join(formatted)
    except Exception as e:
        logger.error("Error executing web search: %s", e, exc_info=True)
        return f"Error executing web search: {str(e)}. Please proceed with local heuristics or scientific_rag."
