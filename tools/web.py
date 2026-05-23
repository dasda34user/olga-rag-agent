def search_web(query: str) -> str:
    """Search the web using DDGS and return summarized results."""
    try:
        from ddgs import DDGS
        with DDGS(timeout=10) as ddgs:
            results = list(ddgs.text(query, max_results=3))
        if not results:
            return "[WebTool] No results found."
        return "[WebTool] " + "\n\n".join(
            f"{r['title']}\n{r['href']}\n{r['body']}"
            for r in results
        )
    except Exception as e:
        return f"[WebTool] Error: {e}"
