import sys
import asyncio
from agent_graph import MultiSourceAgent
from vector_store import VectorStoreManager
from langchain.schema import Document

class MultiSourceRAGOrchestrator:
    def __init__(self):
        """Initialize the Multi-Source RAG system"""
        self.agent = MultiSourceAgent()
        self.vector_manager = VectorStoreManager()
        
    def add_documents_to_vector_store(self, documents: list):
        """Add documents to the vector store for future queries"""
        doc_objects = [Document(page_content=doc, metadata={"source": "user_added"}) for doc in documents]
        self.vector_manager.add_documents(doc_objects)
        print(f"Added {len(documents)} documents to vector store")
    
    def process_query(self, query: str) -> dict:
        """Process a user query through the multi-source RAG workflow"""
        print(f"\n🔍 Processing query: {query}")
        print("=" * 50)
        
        result = self.agent.process_query(query)
        
        print(f"📊 Source Used: {result['source_used']}")
        print(f"🧠 Reasoning: {result['reasoning']}")
        print(f"📝 Answer: {result['answer']}")
        print("=" * 50)
        
        return result
    
    def interactive_mode(self):
        """Run the system in interactive mode"""
        print("🤖 Multi-Source Agentic RAG System")
        print("=" * 50)
        print("Available commands:")
        print("- Type your question to get an answer")
        print("- Type 'add_docs' to add documents to vector store")
        print("- Type 'quit' to exit")
        print("=" * 50)
        
        while True:
            try:
                user_input = input("\n💬 You: ").strip()
                
                if user_input.lower() in ['quit', 'exit', 'q']:
                    print("👋 Goodbye!")
                    break
                
                elif user_input.lower() == 'add_docs':
                    self._handle_document_addition()
                
                elif user_input:
                    result = self.process_query(user_input)
                
                else:
                    print("Please enter a question or command.")
                    
            except KeyboardInterrupt:
                print("\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"❌ Error: {str(e)}")
    
    def _handle_document_addition(self):
        """Handle adding documents to vector store"""
        print("\n📄 Document Addition Mode")
        print("Enter documents (one per line). Type 'done' when finished:")
        
        documents = []
        while True:
            doc = input("Document: ").strip()
            if doc.lower() == 'done':
                break
            elif doc:
                documents.append(doc)
        
        if documents:
            self.add_documents_to_vector_store(documents)
        else:
            print("No documents added.")

def main():
    """Main function to run the Multi-Source RAG system"""
    try:
        # Initialize the orchestrator
        rag_system = MultiSourceRAGOrchestrator()
        
        # Check if query provided as command line argument
        if len(sys.argv) > 1:
            query = " ".join(sys.argv[1:])
            rag_system.process_query(query)
        else:
            # Run in interactive mode
            rag_system.interactive_mode()
            
    except Exception as e:
        print(f"❌ System initialization error: {str(e)}")
        print("\n🔧 Please check your configuration:")
        print("1. Copy .env.example to .env and fill in your API keys")
        print("2. Ensure all required dependencies are installed: pip install -r requirements.txt")
        print("3. Verify your database connection settings (if using SQL)")

if __name__ == "__main__":
    main()