from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain.schema import Document
from typing import List, Optional
import os
from config import Config

class VectorStoreManager:
    def __init__(self):
        self.config = Config()
        self.embeddings = OpenAIEmbeddings(openai_api_key=self.config.OPENAI_API_KEY)
        self.vector_store = Chroma(
            persist_directory=self.config.CHROMA_PERSIST_DIRECTORY,
            embedding_function=self.embeddings
        )
    
    def add_documents(self, documents: List[Document]):
        """Add documents to the vector store"""
        self.vector_store.add_documents(documents)
        self.vector_store.persist()
    
    def similarity_search(self, query: str, k: int = 5) -> List[Document]:
        """Search for similar documents"""
        return self.vector_store.similarity_search(query, k=k)
    
    def similarity_search_with_score(self, query: str, k: int = 5):
        """Search for similar documents with similarity scores"""
        return self.vector_store.similarity_search_with_score(query, k=k)
    
    def delete_collection(self):
        """Delete the entire collection"""
        self.vector_store.delete_collection()
    
    def get_collection_info(self):
        """Get information about the collection"""
        return self.vector_store._collection.count()

class VectorRAGService:
    def __init__(self):
        self.vector_manager = VectorStoreManager()
    
    def query_vector_store(self, query: str, k: int = 3) -> str:
        """Query the vector store and return formatted results"""
        results = self.vector_manager.similarity_search_with_score(query, k=k)
        
        if not results:
            return "No relevant documents found in the vector database."
        
        formatted_results = []
        for doc, score in results:
            formatted_results.append(f"Content: {doc.page_content}\nRelevance Score: {score:.3f}")
        
        return "\n\n".join(formatted_results)