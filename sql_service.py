from sqlalchemy import create_engine, text, inspect
from sqlalchemy.exc import SQLAlchemyError
from typing import List, Dict, Any, Optional
import pandas as pd
from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage
from config import Config

class SQLService:
    def __init__(self):
        self.config = Config()
        self.engine = None
        self.llm = ChatOpenAI(
            openai_api_key=self.config.OPENAI_API_KEY,
            model="gpt-3.5-turbo",
            temperature=0
        )
        self._connect()
    
    def _connect(self):
        """Establish connection to SQL Server"""
        try:
            self.engine = create_engine(self.config.sql_connection_string)
            # Test connection
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            print("SQL Server connection established successfully")
        except Exception as e:
            print(f"Failed to connect to SQL Server: {e}")
            self.engine = None
    
    def get_table_schema(self) -> Dict[str, List[str]]:
        """Get schema information for all tables"""
        if not self.engine:
            return {}
        
        try:
            inspector = inspect(self.engine)
            tables_info = {}
            
            for table_name in inspector.get_table_names():
                columns = inspector.get_columns(table_name)
                column_info = [f"{col['name']} ({col['type']})" for col in columns]
                tables_info[table_name] = column_info
            
            return tables_info
        except Exception as e:
            print(f"Error getting table schema: {e}")
            return {}
    
    def generate_sql_query(self, natural_language_query: str) -> str:
        """Generate SQL query from natural language using LLM"""
        schema_info = self.get_table_schema()
        
        if not schema_info:
            return "Unable to generate SQL query: No database schema available"
        
        # Format schema for LLM
        schema_text = "Available tables and columns:\n"
        for table, columns in schema_info.items():
            schema_text += f"\nTable: {table}\n"
            schema_text += f"Columns: {', '.join(columns)}\n"
        
        system_prompt = f"""You are a SQL expert. Generate a SQL query based on the user's natural language request.
        
        {schema_text}
        
        Rules:
        1. Return ONLY the SQL query, no explanations or markdown formatting
        2. Use proper SQL syntax for SQL Server
        3. Be conservative with JOINs and complex operations
        4. If the request is unclear or impossible, return: "Unable to generate SQL query: [reason]"
        """
        
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=natural_language_query)
        ]
        
        try:
            response = self.llm.invoke(messages)
            return response.content.strip()
        except Exception as e:
            return f"Error generating SQL query: {str(e)}"
    
    def execute_query(self, sql_query: str) -> Dict[str, Any]:
        """Execute SQL query and return results"""
        if not self.engine:
            return {"error": "No database connection available", "data": []}
        
        try:
            with self.engine.connect() as conn:
                result = conn.execute(text(sql_query))
                columns = list(result.keys())
                rows = result.fetchall()
                
                # Convert to list of dictionaries
                data = [dict(zip(columns, row)) for row in rows]
                
                return {
                    "success": True,
                    "data": data,
                    "row_count": len(data),
                    "columns": columns
                }
        except SQLAlchemyError as e:
            return {"error": f"SQL execution error: {str(e)}", "data": []}
    
    def format_query_results(self, query_results: Dict[str, Any]) -> str:
        """Format SQL query results for RAG consumption"""
        if "error" in query_results:
            return f"Database query error: {query_results['error']}"
        
        if not query_results.get("data"):
            return "No data found for the SQL query."
        
        data = query_results["data"]
        row_count = query_results.get("row_count", len(data))
        
        # Create a formatted string representation
        formatted_result = [f"Query returned {row_count} rows:"]
        
        # Show first few rows (limit to avoid overwhelming the context)
        display_limit = min(10, len(data))
        for i, row in enumerate(data[:display_limit]):
            formatted_result.append(f"\nRow {i+1}:")
            for key, value in row.items():
                formatted_result.append(f"  {key}: {value}")
        
        if len(data) > display_limit:
            formatted_result.append(f"\n... and {len(data) - display_limit} more rows")
        
        return "\n".join(formatted_result)

class SQLRAGService:
    def __init__(self):
        self.sql_service = SQLService()
    
    def query_database(self, natural_language_query: str) -> str:
        """Process natural language query and return formatted database results"""
        # Generate SQL query
        sql_query = self.sql_service.generate_sql_query(natural_language_query)
        
        if sql_query.startswith("Unable to generate"):
            return sql_query
        
        # Execute query
        results = self.sql_service.execute_query(sql_query)
        
        # Format results
        formatted_results = self.sql_service.format_query_results(results)
        
        # Include the generated SQL for transparency
        return f"Generated SQL: {sql_query}\n\n{formatted_results}"