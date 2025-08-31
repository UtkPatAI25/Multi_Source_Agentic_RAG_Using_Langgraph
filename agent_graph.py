from langgraph.graph import StateGraph, END
from typing import TypedDict, List, Literal
from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage
from vector_store import VectorRAGService
from web_search import WebRAGService
from sql_service import SQLRAGService
from config import Config

class AgentState(TypedDict):
    query: str
    context: str
    source_used: str
    final_answer: str
    reasoning: str

class MultiSourceAgent:
    def __init__(self):
        self.config = Config()
        self.llm = ChatOpenAI(
            openai_api_key=self.config.OPENAI_API_KEY,
            model="gpt-4",
            temperature=0.1
        )
        self.vector_rag = VectorRAGService()
        self.web_rag = WebRAGService()
        self.sql_rag = SQLRAGService()
        
        # Build the graph
        self.workflow = self._build_graph()
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow"""
        graph = StateGraph(AgentState)
        
        # Add nodes
        graph.add_node("route_query", self._route_query)
        graph.add_node("query_vector", self._query_vector)
        graph.add_node("query_web", self._query_web)
        graph.add_node("query_sql", self._query_sql)
        graph.add_node("generate_response", self._generate_response)
        
        # Add edges
        graph.set_entry_point("route_query")
        graph.add_conditional_edges(
            "route_query",
            self._decide_source,
            {
                "vector": "query_vector",
                "web": "query_web",
                "sql": "query_sql"
            }
        )
        graph.add_edge("query_vector", "generate_response")
        graph.add_edge("query_web", "generate_response")
        graph.add_edge("query_sql", "generate_response")
        graph.add_edge("generate_response", END)
        
        return graph.compile()
    
    def _route_query(self, state: AgentState) -> AgentState:
        """Initial routing node - analyzes query to determine best source"""
        routing_prompt = """You are a query routing agent. Analyze the user's query and determine which data source would be most appropriate:

        1. VECTOR DATABASE: Use for questions about stored documents, knowledge base content, or when the query relates to previously ingested textual information.
        
        2. WEB SEARCH: Use for current events, recent information, trending topics, or when the query requires up-to-date information from the internet.
        
        3. SQL DATABASE: Use for structured data queries, analytics, reporting, or when the query involves specific data retrieval that would benefit from SQL operations.

        Query: {query}

        Respond with ONLY one word: 'vector', 'web', or 'sql'
        """
        
        messages = [
            SystemMessage(content=routing_prompt.format(query=state["query"])),
        ]
        
        try:
            response = self.llm.invoke(messages)
            decision = response.content.strip().lower()
            
            # Validate decision
            if decision not in ["vector", "web", "sql"]:
                decision = "web"  # Default fallback
            
            state["reasoning"] = f"Query routed to {decision} source"
            return state
        except Exception as e:
            state["reasoning"] = f"Routing error: {str(e)}, defaulting to web search"
            return state
    
    def _decide_source(self, state: AgentState) -> str:
        """Conditional edge function to decide which source to use"""
        routing_prompt = """You are a query routing agent. Analyze the user's query and determine which data source would be most appropriate:

        1. VECTOR DATABASE: Use for questions about stored documents, knowledge base content, or when the query relates to previously ingested textual information.
        
        2. WEB SEARCH: Use for current events, recent information, trending topics, or when the query requires up-to-date information from the internet.
        
        3. SQL DATABASE: Use for structured data queries, analytics, reporting, or when the query involves specific data retrieval that would benefit from SQL operations.

        Query: {query}

        Respond with ONLY one word: 'vector', 'web', or 'sql'
        """
        
        messages = [
            SystemMessage(content=routing_prompt.format(query=state["query"])),
        ]
        
        try:
            response = self.llm.invoke(messages)
            decision = response.content.strip().lower()
            
            # Validate decision
            if decision not in ["vector", "web", "sql"]:
                return "web"  # Default fallback
            
            return decision
        except Exception:
            return "web"  # Default fallback
    
    def _query_vector(self, state: AgentState) -> AgentState:
        """Query the vector database"""
        try:
            context = self.vector_rag.query_vector_store(state["query"])
            state["context"] = context
            state["source_used"] = "vector_database"
            return state
        except Exception as e:
            state["context"] = f"Error querying vector database: {str(e)}"
            state["source_used"] = "vector_database_error"
            return state
    
    def _query_web(self, state: AgentState) -> AgentState:
        """Query the web search"""
        try:
            context = self.web_rag.query_web(state["query"])
            state["context"] = context
            state["source_used"] = "web_search"
            return state
        except Exception as e:
            state["context"] = f"Error performing web search: {str(e)}"
            state["source_used"] = "web_search_error"
            return state
    
    def _query_sql(self, state: AgentState) -> AgentState:
        """Query the SQL database"""
        try:
            context = self.sql_rag.query_database(state["query"])
            state["context"] = context
            state["source_used"] = "sql_database"
            return state
        except Exception as e:
            state["context"] = f"Error querying SQL database: {str(e)}"
            state["source_used"] = "sql_database_error"
            return state
    
    def _generate_response(self, state: AgentState) -> AgentState:
        """Generate final response using the retrieved context"""
        response_prompt = """You are a helpful AI assistant. Use the provided context to answer the user's query comprehensively and accurately.

        User Query: {query}
        
        Context from {source_used}:
        {context}
        
        Instructions:
        1. Provide a clear, accurate answer based on the context
        2. If the context doesn't contain enough information, say so
        3. Cite the source of information when relevant
        4. Be concise but thorough
        
        Answer:"""
        
        messages = [
            SystemMessage(content=response_prompt.format(
                query=state["query"],
                source_used=state["source_used"],
                context=state["context"]
            )),
        ]
        
        try:
            response = self.llm.invoke(messages)
            state["final_answer"] = response.content
            return state
        except Exception as e:
            state["final_answer"] = f"Error generating response: {str(e)}"
            return state
    
    def process_query(self, query: str) -> dict:
        """Process a query through the multi-source RAG workflow"""
        initial_state = AgentState(
            query=query,
            context="",
            source_used="",
            final_answer="",
            reasoning=""
        )
        
        try:
            result = self.workflow.invoke(initial_state)
            return {
                "query": query,
                "answer": result["final_answer"],
                "source_used": result["source_used"],
                "reasoning": result["reasoning"],
                "context_preview": result["context"][:200] + "..." if len(result["context"]) > 200 else result["context"]
            }
        except Exception as e:
            return {
                "query": query,
                "answer": f"Error processing query: {str(e)}",
                "source_used": "error",
                "reasoning": "Workflow execution failed",
                "context_preview": ""
            }