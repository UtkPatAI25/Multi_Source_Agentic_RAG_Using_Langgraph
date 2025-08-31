import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    # OpenAI Configuration
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    
    # Tavily Search Configuration
    TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
    
    # SQL Server Configuration
    SQL_SERVER_HOST = os.getenv("SQL_SERVER_HOST", "localhost")
    SQL_SERVER_DATABASE = os.getenv("SQL_SERVER_DATABASE")
    SQL_SERVER_USERNAME = os.getenv("SQL_SERVER_USERNAME")
    SQL_SERVER_PASSWORD = os.getenv("SQL_SERVER_PASSWORD")
    
    # ChromaDB Configuration
    CHROMA_PERSIST_DIRECTORY = os.getenv("CHROMA_PERSIST_DIRECTORY", "./chroma_db")
    
    @property
    def sql_connection_string(self):
        return f"mssql+pyodbc://{self.SQL_SERVER_USERNAME}:{self.SQL_SERVER_PASSWORD}@{self.SQL_SERVER_HOST}/{self.SQL_SERVER_DATABASE}?driver=ODBC+Driver+17+for+SQL+Server"