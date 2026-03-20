"""
Memory Service for Agent Conversation History

Stores and retrieves conversation history from the database to provide
context to agents for better understanding of follow-up questions and
maintaining conversation continuity.

Features:
- Token usage tracking for cost monitoring
- Soft delete for data retention compliance
- Optimized queries with proper indexing
"""
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
from sqlalchemy.orm import Session
from sqlalchemy import desc, and_
import logging

from app.database.schema import ConversationHistory
from app.core.config import settings

_logger = logging.getLogger(__name__)

# Default settings for memory
DEFAULT_MAX_HISTORY = 10  # Maximum number of messages to retrieve
DEFAULT_SESSION_TIMEOUT_HOURS = 24  # How long a session is valid


class MemoryService:
    """
    Service for managing conversation memory in the database.
    Provides methods to store and retrieve conversation history
    for maintaining context across multiple interactions.
    
    Features:
    - Token usage tracking for monitoring LLM costs
    - Soft delete instead of hard delete for audit/compliance
    - Optimized queries using proper indexing
    """
    
    def __init__(self, db: Session, max_history: int = None, session_timeout_hours: int = None):
        """
        Initialize memory service.
        
        Args:
            db: SQLAlchemy database session
            max_history: Maximum number of messages to retrieve (default: 10)
            session_timeout_hours: How long a session is valid in hours (default: 24)
        """
        self.db = db
        self.max_history = max_history or getattr(settings, 'MEMORY_MAX_HISTORY', DEFAULT_MAX_HISTORY)
        self.session_timeout_hours = session_timeout_hours or getattr(
            settings, 'MEMORY_SESSION_TIMEOUT_HOURS', DEFAULT_SESSION_TIMEOUT_HOURS
        )
    
    def store_message(
        self,
        session_id: str,
        role: str,
        content: str,
        user_id: Optional[str] = None,
        sql_query: Optional[str] = None,
        row_count: Optional[int] = None,
        agent_used: Optional[str] = None,
        is_conversational: bool = False,
        prompt_tokens: Optional[int] = None,
        completion_tokens: Optional[int] = None,
        total_tokens: Optional[int] = None
    ) -> ConversationHistory:
        """
        Store a message in conversation history.
        
        Args:
            session_id: Unique session identifier
            role: 'user' or 'assistant'
            content: The message content
            user_id: Optional user identifier
            sql_query: SQL query if generated
            row_count: Number of rows returned
            agent_used: Which agent handled the request
            is_conversational: True if no SQL was generated
            prompt_tokens: Number of tokens in the prompt
            completion_tokens: Number of tokens in the completion
            total_tokens: Total tokens used (prompt + completion)
            
        Returns:
            The created ConversationHistory record
        """
        try:
            # Calculate total tokens if not provided
            if total_tokens is None and prompt_tokens is not None and completion_tokens is not None:
                total_tokens = prompt_tokens + completion_tokens
            
            message = ConversationHistory(
                SESSION_ID=session_id,
                USER_ID=user_id,
                ROLE=role,
                CONTENT=content,
                SQL_QUERY=sql_query,
                ROW_COUNT=row_count,
                AGENT_USED=agent_used,
                IS_CONVERSATIONAL=is_conversational,
                PROMPT_TOKENS=prompt_tokens,
                COMPLETION_TOKENS=completion_tokens,
                TOTAL_TOKENS=total_tokens,
                IS_DELETED=False,
                CREATED_DATE=datetime.now()
            )
            self.db.add(message)
            self.db.commit()
            self.db.refresh(message)
            _logger.debug(f"Stored {role} message for session {session_id} (tokens: {total_tokens})")
            return message
        except Exception as e:
            _logger.error(f"Failed to store message: {e}")
            self.db.rollback()
            raise
    
    def get_conversation_history(
        self,
        session_id: str,
        limit: Optional[int] = None,
        include_expired: bool = False,
        include_deleted: bool = False
    ) -> List[Dict[str, Any]]:
        """
        Retrieve conversation history for a session.
        
        Args:
            session_id: Unique session identifier
            limit: Maximum number of messages to retrieve (uses default if None)
            include_expired: If False, only return messages within session timeout
            include_deleted: If False, exclude soft-deleted messages
            
        Returns:
            List of message dictionaries with role, content, sql_query, token usage, etc.
        """
        try:
            limit = limit or self.max_history
            
            # Base query with session filter
            query = self.db.query(ConversationHistory).filter(
                ConversationHistory.SESSION_ID == session_id
            )
            
            # Filter out soft-deleted messages unless explicitly requested
            if not include_deleted:
                query = query.filter(ConversationHistory.IS_DELETED == False)
            
            # Filter by session timeout unless include_expired is True
            if not include_expired:
                cutoff_time = datetime.now() - timedelta(hours=self.session_timeout_hours)
                query = query.filter(ConversationHistory.CREATED_DATE >= cutoff_time)
            
            # Order by created date descending and limit
            messages = query.order_by(desc(ConversationHistory.CREATED_DATE)).limit(limit).all()
            
            # Reverse to get chronological order
            messages = list(reversed(messages))
            
            return [
                {
                    "message_id": msg.MESSAGE_ID,
                    "role": msg.ROLE,
                    "content": msg.CONTENT,
                    "sql_query": msg.SQL_QUERY,
                    "row_count": msg.ROW_COUNT,
                    "agent_used": msg.AGENT_USED,
                    "is_conversational": msg.IS_CONVERSATIONAL,
                    "prompt_tokens": msg.PROMPT_TOKENS,
                    "completion_tokens": msg.COMPLETION_TOKENS,
                    "total_tokens": msg.TOTAL_TOKENS,
                    "created_date": msg.CREATED_DATE.isoformat() if msg.CREATED_DATE else None
                }
                for msg in messages
            ]
        except Exception as e:
            _logger.error(f"Failed to retrieve conversation history: {e}")
            return []
    
    def get_formatted_history(
        self,
        session_id: str,
        limit: Optional[int] = None,
        include_sql: bool = True
    ) -> str:
        """
        Get conversation history formatted as a string for LLM context.
        
        Args:
            session_id: Unique session identifier
            limit: Maximum number of messages to retrieve
            include_sql: Whether to include SQL queries in the formatted output
            
        Returns:
            Formatted string of conversation history
        """
        history = self.get_conversation_history(session_id, limit)
        
        if not history:
            return ""
        
        formatted_parts = []
        for msg in history:
            role = "User" if msg["role"] == "user" else "Assistant"
            formatted_parts.append(f"{role}: {msg['content']}")
            
            if include_sql and msg["sql_query"]:
                formatted_parts.append(f"[SQL Generated: {msg['sql_query'][:200]}{'...' if len(msg['sql_query']) > 200 else ''}]")
                if msg["row_count"] is not None:
                    formatted_parts.append(f"[Returned {msg['row_count']} rows]")
        
        return "\n".join(formatted_parts)
    
    def get_last_sql_query(self, session_id: str, include_deleted: bool = False) -> Optional[str]:
        """
        Get the last SQL query from the conversation history.
        
        Args:
            session_id: Unique session identifier
            include_deleted: If False, exclude soft-deleted messages
            
        Returns:
            The last SQL query or None if not found
        """
        try:
            query = self.db.query(ConversationHistory).filter(
                ConversationHistory.SESSION_ID == session_id,
                ConversationHistory.SQL_QUERY.isnot(None)
            )
            
            # Filter out soft-deleted unless requested
            if not include_deleted:
                query = query.filter(ConversationHistory.IS_DELETED == False)
            
            message = query.order_by(desc(ConversationHistory.CREATED_DATE)).first()
            
            return message.SQL_QUERY if message else None
        except Exception as e:
            _logger.error(f"Failed to get last SQL query: {e}")
            return None
    
    def get_context_for_agents(
        self,
        session_id: str,
        limit: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Get context information for agents including history and last SQL.
        
        Args:
            session_id: Unique session identifier
            limit: Maximum number of messages to retrieve
            
        Returns:
            Dictionary with conversation history and context
        """
        history = self.get_conversation_history(session_id, limit)
        last_sql = self.get_last_sql_query(session_id)
        
        return {
            "history": history,
            "formatted_history": self.get_formatted_history(session_id, limit),
            "last_sql_query": last_sql,
            "message_count": len(history)
        }
    
    def clear_session_history(self, session_id: str, hard_delete: bool = False) -> int:
        """
        Clear all conversation history for a session using soft delete.
        
        Args:
            session_id: Unique session identifier
            hard_delete: If True, permanently delete records; otherwise soft delete
            
        Returns:
            Number of messages affected
        """
        try:
            if hard_delete:
                # Permanent deletion (use with caution)
                count = self.db.query(ConversationHistory).filter(
                    ConversationHistory.SESSION_ID == session_id
                ).delete()
            else:
                # Soft delete - mark as deleted
                count = self.db.query(ConversationHistory).filter(
                    ConversationHistory.SESSION_ID == session_id,
                    ConversationHistory.IS_DELETED == False
                ).update({
                    ConversationHistory.IS_DELETED: True,
                    ConversationHistory.DELETED_DATE: datetime.now()
                })
            
            self.db.commit()
            _logger.info(f"{'Hard' if hard_delete else 'Soft'} deleted {count} messages for session {session_id}")
            return count
        except Exception as e:
            _logger.error(f"Failed to clear session history: {e}")
            self.db.rollback()
            raise
    
    def cleanup_expired_sessions(self, hard_delete: bool = False) -> int:
        """
        Remove conversation history older than session timeout.
        Should be called periodically (e.g., by a background task).
        
        Args:
            hard_delete: If True, permanently delete records; otherwise soft delete
            
        Returns:
            Number of messages affected
        """
        try:
            cutoff_time = datetime.now() - timedelta(hours=self.session_timeout_hours)
            
            if hard_delete:
                # Permanent deletion of old records (for cleanup jobs)
                count = self.db.query(ConversationHistory).filter(
                    ConversationHistory.CREATED_DATE < cutoff_time
                ).delete()
            else:
                # Soft delete expired messages that aren't already deleted
                count = self.db.query(ConversationHistory).filter(
                    ConversationHistory.CREATED_DATE < cutoff_time,
                    ConversationHistory.IS_DELETED == False
                ).update({
                    ConversationHistory.IS_DELETED: True,
                    ConversationHistory.DELETED_DATE: datetime.now()
                })
            
            self.db.commit()
            _logger.info(f"{'Hard' if hard_delete else 'Soft'} deleted {count} expired conversation messages")
            return count
        except Exception as e:
            _logger.error(f"Failed to cleanup expired sessions: {e}")
            self.db.rollback()
            raise
    
    def purge_deleted_messages(self, older_than_days: int = 30) -> int:
        """
        Permanently delete soft-deleted messages older than specified days.
        Use this for data retention compliance.
        
        Args:
            older_than_days: Delete soft-deleted messages older than this many days
            
        Returns:
            Number of messages permanently deleted
        """
        try:
            cutoff_time = datetime.now() - timedelta(days=older_than_days)
            count = self.db.query(ConversationHistory).filter(
                ConversationHistory.IS_DELETED == True,
                ConversationHistory.DELETED_DATE < cutoff_time
            ).delete()
            self.db.commit()
            _logger.info(f"Purged {count} soft-deleted messages older than {older_than_days} days")
            return count
        except Exception as e:
            _logger.error(f"Failed to purge deleted messages: {e}")
            self.db.rollback()
            raise
    
    def restore_session_history(self, session_id: str) -> int:
        """
        Restore soft-deleted conversation history for a session.
        
        Args:
            session_id: Unique session identifier
            
        Returns:
            Number of messages restored
        """
        try:
            count = self.db.query(ConversationHistory).filter(
                ConversationHistory.SESSION_ID == session_id,
                ConversationHistory.IS_DELETED == True
            ).update({
                ConversationHistory.IS_DELETED: False,
                ConversationHistory.DELETED_DATE: None
            })
            self.db.commit()
            _logger.info(f"Restored {count} messages for session {session_id}")
            return count
        except Exception as e:
            _logger.error(f"Failed to restore session history: {e}")
            self.db.rollback()
            raise
    
    def get_session_token_usage(self, session_id: str, include_deleted: bool = False) -> Dict[str, Any]:
        """
        Get total token usage for a session.
        
        Args:
            session_id: Unique session identifier
            include_deleted: If True, include soft-deleted messages in calculation
            
        Returns:
            Dictionary with token usage statistics
        """
        try:
            from sqlalchemy import func
            
            query = self.db.query(
                func.sum(ConversationHistory.PROMPT_TOKENS).label('total_prompt_tokens'),
                func.sum(ConversationHistory.COMPLETION_TOKENS).label('total_completion_tokens'),
                func.sum(ConversationHistory.TOTAL_TOKENS).label('total_tokens'),
                func.count(ConversationHistory.MESSAGE_ID).label('message_count')
            ).filter(
                ConversationHistory.SESSION_ID == session_id
            )
            
            if not include_deleted:
                query = query.filter(ConversationHistory.IS_DELETED == False)
            
            result = query.first()
            
            return {
                "session_id": session_id,
                "total_prompt_tokens": result.total_prompt_tokens or 0,
                "total_completion_tokens": result.total_completion_tokens or 0,
                "total_tokens": result.total_tokens or 0,
                "message_count": result.message_count or 0
            }
        except Exception as e:
            _logger.error(f"Failed to get session token usage: {e}")
            return {
                "session_id": session_id,
                "total_prompt_tokens": 0,
                "total_completion_tokens": 0,
                "total_tokens": 0,
                "message_count": 0,
                "error": str(e)
            }


def get_memory_service(db: Session) -> MemoryService:
    """
    Factory function to get a MemoryService instance.
    
    Args:
        db: SQLAlchemy database session
        
    Returns:
        MemoryService instance
    """
    return MemoryService(db)
