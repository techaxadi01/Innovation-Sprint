import time
from typing import List, Dict, Any, Optional
from duckduckgo_search import DDGS

class WebSearchTool:
    """
    DuckDuckGo open-source search tool.
    Provides fast web querying, news retrieval, and snippet aggregation
    with zero proprietary API keys required.
    """

    def __init__(self, max_results: int = 4, timeout: int = 5):
        self.max_results = max_results
        self.timeout = timeout

    def search(self, query: str, search_type: str = "text") -> Dict[str, Any]:
        """
        Executes web search for query.
        Returns dictionary containing:
        - 'results': list of dicts with title, url, snippet
        - 'formatted_context': concatenated snippets for prompt injection
        - 'latency': execution time in seconds
        - 'error': error message if failed
        """
        start_time = time.time()
        results: List[Dict[str, str]] = []
        error_msg: Optional[str] = None

        # Clean and optimize query
        cleaned_query = query.strip()

        try:
            with DDGS(timeout=self.timeout) as ddgs:
                # 1. Try HTML backend first for general queries
                raw_results = []
                try:
                    raw_results = list(ddgs.text(cleaned_query, backend="html", max_results=self.max_results))
                except Exception:
                    pass

                # 2. If no results or news query, try news backend
                if not raw_results and ("news" in cleaned_query.lower() or "latest" in cleaned_query.lower()):
                    try:
                        raw_results = list(ddgs.news(cleaned_query, max_results=self.max_results))
                    except Exception:
                        pass

                # 3. If still empty, try lite backend or default
                if not raw_results:
                    try:
                        raw_results = list(ddgs.text(cleaned_query, backend="lite", max_results=self.max_results))
                    except Exception:
                        pass

                # Normalize results
                for item in raw_results:
                    title = item.get("title", "No Title")
                    url = item.get("href") or item.get("url") or item.get("link", "")
                    snippet = item.get("body") or item.get("snippet") or item.get("description", "")
                    
                    if title and snippet:
                        results.append({
                            "title": title,
                            "url": url,
                            "snippet": snippet,
                            "source": "DuckDuckGo Web Search"
                        })

        except Exception as e:
            error_msg = f"Web search encountered an issue: {str(e)}"

        elapsed = time.time() - start_time

        # Format context for LLM synthesis
        context_parts = []
        for i, r in enumerate(results, 1):
            context_parts.append(
                f"[Source {i}]: {r['title']}\nURL: {r['url']}\nSnippet: {r['snippet']}"
            )
        formatted_context = "\n\n".join(context_parts) if context_parts else "No web results found."

        return {
            "query": query,
            "results": results,
            "formatted_context": formatted_context,
            "latency": round(elapsed, 3),
            "error": error_msg,
            "count": len(results)
        }
