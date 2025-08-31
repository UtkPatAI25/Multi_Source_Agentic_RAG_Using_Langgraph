from main import MultiSourceRAGOrchestrator
from langchain.schema import Document

def demonstrate_multi_source_rag():
    """Demonstrate the Multi-Source RAG system with example queries"""
    
    print("🚀 Multi-Source Agentic RAG Demonstration")
    print("=" * 60)
    
    # Initialize the system
    try:
        rag_system = MultiSourceRAGOrchestrator()
    except Exception as e:
        print(f"❌ Failed to initialize RAG system: {e}")
        return
    
    # Add some sample documents to vector store
    print("\n📚 Adding sample documents to vector store...")
    sample_documents = [
        "Python is a high-level programming language known for its simplicity and readability. It supports multiple programming paradigms including procedural, object-oriented, and functional programming.",
        "Machine learning is a subset of artificial intelligence that enables computers to learn and make decisions from data without being explicitly programmed for every task.",
        "LangChain is a framework for developing applications powered by language models. It provides tools for chaining together different components to create complex AI workflows.",
        "Vector databases store data as high-dimensional vectors, enabling semantic search and similarity matching for AI applications."
    ]
    
    rag_system.add_documents_to_vector_store(sample_documents)
    
    # Example queries that should route to different sources
    example_queries = [
        {
            "query": "What is Python programming language?",
            "expected_source": "vector_database",
            "description": "Should use vector database (document content)"
        },
        {
            "query": "What are the latest news about OpenAI?",
            "expected_source": "web_search", 
            "description": "Should use web search (current events)"
        },
        {
            "query": "Show me all customers with orders over $1000",
            "expected_source": "sql_database",
            "description": "Should use SQL database (structured data query)"
        },
        {
            "query": "Explain machine learning concepts",
            "expected_source": "vector_database",
            "description": "Should use vector database (knowledge base content)"
        },
        {
            "query": "What's trending on social media today?",
            "expected_source": "web_search",
            "description": "Should use web search (current trends)"
        }
    ]
    
    print("\n🧪 Running example queries...")
    print("=" * 60)
    
    for i, example in enumerate(example_queries, 1):
        print(f"\n📝 Example {i}: {example['description']}")
        print(f"Query: '{example['query']}'")
        print(f"Expected Source: {example['expected_source']}")
        print("-" * 40)
        
        try:
            result = rag_system.process_query(example['query'])
            
            # Check if routing was correct
            routing_correct = example['expected_source'] in result['source_used']
            status = "✅ Correct" if routing_correct else "⚠️  Different"
            print(f"Routing: {status} (Used: {result['source_used']})")
            
        except Exception as e:
            print(f"❌ Error processing query: {e}")
        
        print("=" * 60)
    
    print("\n🎯 Demonstration completed!")
    print("\nNext steps:")
    print("1. Copy .env.example to .env and configure your API keys")
    print("2. Run 'python main.py' for interactive mode")
    print("3. Or run 'python main.py \"your question here\"' for single queries")

def test_individual_components():
    """Test individual components separately"""
    print("\n🔧 Testing Individual Components")
    print("=" * 40)
    
    # Test Vector Store
    print("\n1. Testing Vector Store...")
    try:
        from vector_store import VectorRAGService
        vector_service = VectorRAGService()
        result = vector_service.query_vector_store("test query")
        print(f"✅ Vector store operational")
    except Exception as e:
        print(f"❌ Vector store error: {e}")
    
    # Test Web Search
    print("\n2. Testing Web Search...")
    try:
        from web_search import WebRAGService
        web_service = WebRAGService()
        # This will fail without API key, but we can check import
        print(f"✅ Web search module loaded")
    except Exception as e:
        print(f"❌ Web search error: {e}")
    
    # Test SQL Service
    print("\n3. Testing SQL Service...")
    try:
        from sql_service import SQLRAGService
        sql_service = SQLRAGService()
        # This will fail without database connection, but we can check import
        print(f"✅ SQL service module loaded")
    except Exception as e:
        print(f"❌ SQL service error: {e}")

if __name__ == "__main__":
    demonstrate_multi_source_rag()
    test_individual_components()