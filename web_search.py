from tavily import TavilyClient
from typing import List, Dict, Any
from config import Config

class WebSearchService:
    def __init__(self):
        self.config = Config()
        self.client = TavilyClient(api_key=self.config.TAVILY_API_KEY)
    
    def search(self, query: str, max_results: int = 5) -> Dict[str, Any]:
        """Perform web search using Tavily"""
        try:
            response = self.client.search(
                query=query,
                search_depth="advanced",
                max_results=max_results,
                include_answer=True,
                include_raw_content=False
            )
            return response
        except Exception as e:
            return {
                "error": f"Web search failed: {str(e)}",
                "results": [],
                "answer": ""
            }
    
    def format_search_results(self, search_response: Dict[str, Any]) -> str:
        """Format search results for RAG consumption"""
        if "error" in search_response:
            return f"Web search error: {search_response['error']}"
        
        formatted_result = []
        
        # Include the answer if available
        if search_response.get("answer"):
            formatted_result.append(f"Direct Answer: {search_response['answer']}")
        
        # Include individual search results
        if search_response.get("results"):
            formatted_result.append("\nSearch Results:")
            for i, result in enumerate(search_response["results"], 1):
                title = result.get("title", "No title")
                content = result.get("content", "No content")
                url = result.get("url", "No URL")
                
                formatted_result.append(f"\n{i}. {title}")
                formatted_result.append(f"   URL: {url}")
                formatted_result.append(f"   Content: {content[:500]}...")
        
        return "\n".join(formatted_result) if formatted_result else "No web search results found."

class WebRAGService:
    def __init__(self):
        self.web_search = WebSearchService()
    
    def query_web(self, query: str, max_results: int = 3) -> str:
        """Query the web and return formatted results for RAG"""
        search_response = self.web_search.search(query, max_results)
        return self.web_search.format_search_results(search_response)