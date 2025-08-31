# Multi-Source Agentic RAG Workflow

An intelligent RAG (Retrieval-Augmented Generation) system that automatically routes queries to the most appropriate data source: Vector Database, Web Search, or SQL Database.

## 🚀 Features

- **Intelligent Query Routing**: Uses LLM-powered decision making to route queries to the optimal data source
- **Multi-Source Integration**: Seamlessly connects to:
  - Vector Database (ChromaDB) for document similarity search
  - Web Search (Tavily API) for current information
  - SQL Server for structured data queries
- **LangGraph Workflow**: Orchestrates the entire process using LangGraph's state management
- **Natural Language SQL**: Converts natural language queries into SQL automatically
- **Interactive CLI**: Easy-to-use command-line interface

## 📋 Requirements

- Python 3.12+
- OpenAI API key
- Tavily API key (for web search)
- SQL Server (optional, for database queries)

## 🛠️ Installation

1. Clone or download this repository
2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Configure environment variables:
```bash
cp .env.example .env
```

4. Edit `.env` file with your API keys and database credentials:
```env
OPENAI_API_KEY=your_openai_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here
SQL_SERVER_HOST=localhost
SQL_SERVER_DATABASE=your_database_name
SQL_SERVER_USERNAME=your_username
SQL_SERVER_PASSWORD=your_password
```

## 🎯 Usage

### Interactive Mode
```bash
python main.py
```

### Single Query
```bash
python main.py "What is machine learning?"
```

### Example Demonstration
```bash
python example_usage.py
```

## 🏗️ Architecture

```
User Query
    ↓
[Query Router] ← LLM decides best source
    ↓
┌─────────────────┬──────────────────┬──────────────────┐
│ Vector Database │   Web Search     │   SQL Database   │
│ (ChromaDB)      │   (Tavily)       │   (SQL Server)   │
└─────────────────┴──────────────────┴──────────────────┘
    ↓
[Response Generator] ← Synthesizes final answer
    ↓
Final Response
```

## 📁 Project Structure

```
├── main.py                 # Main orchestrator and CLI
├── agent_graph.py          # LangGraph workflow definition
├── vector_store.py         # Vector database integration
├── web_search.py          # Web search integration
├── sql_service.py         # SQL database integration
├── config.py              # Configuration management
├── example_usage.py       # Usage examples
├── requirements.txt       # Dependencies
└── .env.example          # Environment template
```

## 🔍 Query Routing Logic

The system automatically determines the best data source based on query characteristics:

- **Vector Database**: Document content, knowledge base queries, stored information
- **Web Search**: Current events, recent news, trending topics
- **SQL Database**: Structured data queries, analytics, reporting

## 🧪 Examples

### Vector Database Query
```
Query: "What is Python programming?"
→ Routes to Vector Database
→ Returns: Information from stored documents
```

### Web Search Query
```
Query: "Latest news about AI developments"
→ Routes to Web Search
→ Returns: Current web results
```

### SQL Database Query
```
Query: "Show customers with orders over $1000"
→ Routes to SQL Database  
→ Returns: Generated SQL query results
```

## 🔧 Customization

### Adding Custom Documents
```python
from main import MultiSourceRAGOrchestrator

rag = MultiSourceRAGOrchestrator()
documents = ["Your custom document content here"]
rag.add_documents_to_vector_store(documents)
```

### Modifying Routing Logic
Edit the routing prompts in `agent_graph.py` to customize how queries are classified.

### Adding New Data Sources
1. Create a new service class (similar to `vector_store.py`)
2. Add routing logic in `agent_graph.py`
3. Update the workflow graph

## 🚨 Troubleshooting

### Common Issues

1. **Missing API Keys**
   - Ensure all required API keys are set in `.env`
   
2. **Database Connection Issues**
   - Verify SQL Server connection parameters
   - Check if SQL Server is running and accessible

3. **Module Import Errors**
   - Install all requirements: `pip install -r requirements.txt`
   - Ensure Python 3.12+ is being used

### Error Messages

- `"No database connection available"`: Check SQL Server configuration
- `"Web search failed"`: Verify Tavily API key
- `"Vector store error"`: Check ChromaDB installation and permissions

## 🤝 Contributing

Feel free to contribute by:
- Adding new data sources
- Improving routing logic
- Enhancing error handling
- Adding more examples

## 📄 License

This project is open source. Feel free to use and modify as needed.

## 🔗 Dependencies

- `langchain`: LLM framework
- `langgraph`: Workflow orchestration
- `chromadb`: Vector database
- `tavily-python`: Web search API
- `sqlalchemy`: Database connectivity
- `openai`: LLM API access