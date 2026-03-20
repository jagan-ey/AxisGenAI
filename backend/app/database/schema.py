from sqlalchemy import Column, Integer, String, Date, DateTime, Boolean, Text, Index
from sqlalchemy.ext.declarative import declarative_base

Base = declarative_base()


class PredefinedQueries(Base):
    """PREDEFINED_QUERIES - Store predefined queries in database"""
    __tablename__ = 'predefined_queries'
    
    QUERY_ID = Column(Integer, primary_key=True, autoincrement=True)
    QUERY_KEY = Column(String(50), unique=True, nullable=False)  # e.g., "rekyc_freeze"
    QUESTION = Column(Text, nullable=False)  # The question text (used for matching)
    SQL_QUERY = Column(Text, nullable=False)  # The SQL query
    DESCRIPTION = Column(String(500))  # Description of what the query does
    IS_ACTIVE = Column(Boolean, default=True)  # Enable/disable query
    CREATED_DATE = Column(Date)
    UPDATED_DATE = Column(Date)
    CREATED_BY = Column(String(50))
    UPDATED_BY = Column(String(50))


class ConversationHistory(Base):
    """CONVERSATION_HISTORY - Store conversation history for agent memory"""
    __tablename__ = 'conversation_history'
    
    MESSAGE_ID = Column(Integer, primary_key=True, autoincrement=True)
    SESSION_ID = Column(String(100), nullable=False)  # Unique session identifier
    USER_ID = Column(String(100), nullable=True)  # User identifier (optional)
    ROLE = Column(String(20), nullable=False)  # 'user' or 'assistant'
    CONTENT = Column(Text, nullable=False)  # The message content
    SQL_QUERY = Column(Text, nullable=True)  # SQL query if generated
    ROW_COUNT = Column(Integer, nullable=True)  # Number of rows returned
    AGENT_USED = Column(String(50), nullable=True)  # Which agent handled the request
    IS_CONVERSATIONAL = Column(Boolean, default=False)  # True if no SQL was generated
    
    # Token usage tracking
    PROMPT_TOKENS = Column(Integer, nullable=True)  # Number of tokens in prompt
    COMPLETION_TOKENS = Column(Integer, nullable=True)  # Number of tokens in completion
    TOTAL_TOKENS = Column(Integer, nullable=True)  # Total tokens used
    
    # Soft delete support
    IS_DELETED = Column(Boolean, default=False, nullable=False)  # Soft delete flag
    DELETED_DATE = Column(DateTime, nullable=True)  # When the message was soft deleted
    
    CREATED_DATE = Column(DateTime, nullable=False)
    
    __table_args__ = (
        # Composite index for session queries with soft delete filter (most common query pattern)
        Index('ix_conversation_session_active', 'SESSION_ID', 'IS_DELETED', 'CREATED_DATE'),
        # Index for user-based queries
        Index('ix_conversation_user_active', 'USER_ID', 'IS_DELETED', 'CREATED_DATE'),
        # Index for cleanup queries (finding old/deleted records)
        Index('ix_conversation_cleanup', 'IS_DELETED', 'CREATED_DATE'),
        # Index for finding last SQL query quickly
        Index('ix_conversation_session_sql', 'SESSION_ID', 'IS_DELETED', 'SQL_QUERY'),
    )

