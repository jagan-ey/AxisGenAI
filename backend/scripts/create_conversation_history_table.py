"""
Script to create the conversation_history table in the database.
Run this script once to create the table for memory/session tracking.

Usage:
    cd backend
    python scripts/create_conversation_history_table.py
"""
import sys
import os

# Add parent directory to path so we can import app modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sqlalchemy import create_engine, text, inspect
from app.core.config import settings
from app.database.schema import Base, ConversationHistory


def get_db_url():
    """Build database URL from settings"""
    return (
        f"mssql+pyodbc://{settings.DB_USER}:{settings.DB_PASSWORD}@"
        f"{settings.DB_SERVER}/{settings.DB_NAME}"
        f"?driver=ODBC+Driver+17+for+SQL+Server"
    )


def create_table():
    """Create the conversation_history table if it doesn't exist"""
    db_url = get_db_url()
    print(f"Connecting to database: {settings.DB_SERVER}/{settings.DB_NAME}")
    
    engine = create_engine(db_url)
    
    # Check if table already exists
    inspector = inspect(engine)
    existing_tables = inspector.get_table_names()
    
    if 'conversation_history' in existing_tables:
        print("✅ Table 'conversation_history' already exists.")
        
        # Check if all columns exist
        columns = [col['name'] for col in inspector.get_columns('conversation_history')]
        print(f"   Existing columns: {', '.join(columns)}")
        
        # Check for new columns that might need to be added
        required_columns = [
            'MESSAGE_ID', 'SESSION_ID', 'USER_ID', 'ROLE', 'CONTENT', 
            'SQL_QUERY', 'ROW_COUNT', 'AGENT_USED', 'IS_CONVERSATIONAL',
            'PROMPT_TOKENS', 'COMPLETION_TOKENS', 'TOTAL_TOKENS',
            'IS_DELETED', 'DELETED_DATE', 'CREATED_DATE'
        ]
        
        missing_columns = [col for col in required_columns if col not in columns]
        if missing_columns:
            print(f"⚠️  Missing columns: {', '.join(missing_columns)}")
            print("   Run the ALTER TABLE statements below to add them:")
            
            alter_statements = []
            if 'PROMPT_TOKENS' not in columns:
                alter_statements.append("ALTER TABLE conversation_history ADD PROMPT_TOKENS INT NULL;")
            if 'COMPLETION_TOKENS' not in columns:
                alter_statements.append("ALTER TABLE conversation_history ADD COMPLETION_TOKENS INT NULL;")
            if 'TOTAL_TOKENS' not in columns:
                alter_statements.append("ALTER TABLE conversation_history ADD TOTAL_TOKENS INT NULL;")
            if 'IS_DELETED' not in columns:
                alter_statements.append("ALTER TABLE conversation_history ADD IS_DELETED BIT NOT NULL DEFAULT 0;")
            if 'DELETED_DATE' not in columns:
                alter_statements.append("ALTER TABLE conversation_history ADD DELETED_DATE DATETIME NULL;")
            
            for stmt in alter_statements:
                print(f"   {stmt}")
        else:
            print("   All required columns present.")
        return
    
    print("Creating 'conversation_history' table...")
    
    # Create only the ConversationHistory table
    ConversationHistory.__table__.create(engine, checkfirst=True)
    
    print("✅ Table 'conversation_history' created successfully!")
    
    # Verify creation
    inspector = inspect(engine)
    columns = [col['name'] for col in inspector.get_columns('conversation_history')]
    print(f"   Columns: {', '.join(columns)}")
    
    indexes = inspector.get_indexes('conversation_history')
    print(f"   Indexes: {', '.join([idx['name'] for idx in indexes])}")


def create_table_raw_sql():
    """Alternative: Create table using raw SQL if SQLAlchemy method fails"""
    db_url = get_db_url()
    engine = create_engine(db_url)
    
    create_sql = """
    IF NOT EXISTS (SELECT * FROM sys.tables WHERE name = 'conversation_history')
    BEGIN
        CREATE TABLE conversation_history (
            MESSAGE_ID INT IDENTITY(1,1) PRIMARY KEY,
            SESSION_ID NVARCHAR(100) NOT NULL,
            USER_ID NVARCHAR(100) NULL,
            ROLE NVARCHAR(20) NOT NULL,
            CONTENT NVARCHAR(MAX) NOT NULL,
            SQL_QUERY NVARCHAR(MAX) NULL,
            ROW_COUNT INT NULL,
            AGENT_USED NVARCHAR(50) NULL,
            IS_CONVERSATIONAL BIT DEFAULT 0,
            PROMPT_TOKENS INT NULL,
            COMPLETION_TOKENS INT NULL,
            TOTAL_TOKENS INT NULL,
            IS_DELETED BIT NOT NULL DEFAULT 0,
            DELETED_DATE DATETIME NULL,
            CREATED_DATE DATETIME NOT NULL
        );
        
        -- Create indexes for performance
        CREATE INDEX ix_conversation_session_active 
            ON conversation_history (SESSION_ID, IS_DELETED, CREATED_DATE);
        CREATE INDEX ix_conversation_user_active 
            ON conversation_history (USER_ID, IS_DELETED, CREATED_DATE);
        CREATE INDEX ix_conversation_cleanup 
            ON conversation_history (IS_DELETED, CREATED_DATE);
        CREATE INDEX ix_conversation_session_sql 
            ON conversation_history (SESSION_ID, IS_DELETED);
            
        PRINT 'Table conversation_history created successfully';
    END
    ELSE
    BEGIN
        PRINT 'Table conversation_history already exists';
    END
    """
    
    with engine.connect() as conn:
        conn.execute(text(create_sql))
        conn.commit()
    
    print("✅ Raw SQL execution completed!")


if __name__ == "__main__":
    print("=" * 60)
    print("Conversation History Table Creation Script")
    print("=" * 60)
    
    try:
        create_table()
    except Exception as e:
        print(f"❌ SQLAlchemy method failed: {e}")
        print("\nTrying raw SQL method...")
        try:
            create_table_raw_sql()
        except Exception as e2:
            print(f"❌ Raw SQL method also failed: {e2}")
            print("\nPlease run this SQL manually in SSMS or Azure Data Studio:")
            print("""
CREATE TABLE conversation_history (
    MESSAGE_ID INT IDENTITY(1,1) PRIMARY KEY,
    SESSION_ID NVARCHAR(100) NOT NULL,
    USER_ID NVARCHAR(100) NULL,
    ROLE NVARCHAR(20) NOT NULL,
    CONTENT NVARCHAR(MAX) NOT NULL,
    SQL_QUERY NVARCHAR(MAX) NULL,
    ROW_COUNT INT NULL,
    AGENT_USED NVARCHAR(50) NULL,
    IS_CONVERSATIONAL BIT DEFAULT 0,
    PROMPT_TOKENS INT NULL,
    COMPLETION_TOKENS INT NULL,
    TOTAL_TOKENS INT NULL,
    IS_DELETED BIT NOT NULL DEFAULT 0,
    DELETED_DATE DATETIME NULL,
    CREATED_DATE DATETIME NOT NULL
);

CREATE INDEX ix_conversation_session_active 
    ON conversation_history (SESSION_ID, IS_DELETED, CREATED_DATE);
CREATE INDEX ix_conversation_user_active 
    ON conversation_history (USER_ID, IS_DELETED, CREATED_DATE);
CREATE INDEX ix_conversation_cleanup 
    ON conversation_history (IS_DELETED, CREATED_DATE);
CREATE INDEX ix_conversation_session_sql 
    ON conversation_history (SESSION_ID, IS_DELETED);
            """)
            sys.exit(1)
    
    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)
