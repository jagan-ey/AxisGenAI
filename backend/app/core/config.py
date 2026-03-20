"""
Configuration settings for the application
"""
from pydantic_settings import BaseSettings
from pydantic import Field, AliasChoices
from typing import List


class Settings(BaseSettings):
    # Application
    APP_NAME: str = "GenAI CCM Platform"
    DEBUG: bool = True
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    
    # LLM Provider Configuration
    LLM_PROVIDER: str = Field(
        default="azure",
        validation_alias=AliasChoices("LLM_PROVIDER"),
    )
    
    # Azure OpenAI Configuration
    # Supports BOTH legacy env vars and the new AZURE_OPENAI_* env vars
    OPENAI_API_KEY: str = Field(
        default="",
        validation_alias=AliasChoices("AZURE_OPENAI_API_KEY", "OPENAI_API_KEY"),
    )
    AZURE_ENDPOINT: str = Field(
        default="",
        validation_alias=AliasChoices("AZURE_OPENAI_ENDPOINT", "AZURE_ENDPOINT"),
    )
    AZURE_DEPLOYMENT_NAME: str = Field(
        default="gpt-4o-mini",
        validation_alias=AliasChoices("AZURE_OPENAI_CHAT_DEPLOYMENT", "AZURE_DEPLOYMENT_NAME"),
    )
    AZURE_API_VERSION: str = Field(
        default="2025-01-01-preview",
        validation_alias=AliasChoices("AZURE_OPENAI_API_VERSION", "AZURE_API_VERSION"),
    )
    
    # Gemini Configuration
    GEMINI_API_KEY: str = Field(
        default="",
        validation_alias=AliasChoices("GEMINI_API_KEY"),
    )
    GEMINI_MODEL: str = Field(
        default="gemini-1.5-pro",
        validation_alias=AliasChoices("GEMINI_MODEL"),
    )
    
    LLM_TEMPERATURE: float = 0.3  # Low temperature for deterministic SQL generation
    
    # SQL Server Database (Main Application Database)
    # NOTE: These are development defaults. In production, set via environment variables.
    DB_DRIVER: str = "ODBC Driver 17 for SQL Server"
    DB_SERVER: str = ""  # Set via DB_SERVER environment variable
    DB_USERNAME: str = ""
    DB_PASSWORD: str = ""
    DB_NAME: str = ""  # Set via DB_NAME environment variable
    
    # Knowledge Base Database (Regulatory Data Mart)
    # This is the database where the dimension tables are located (e.g., regulatory_data_mart)
    # If not specified, defaults to main DB settings (for backward compatibility)
    KB_DB_SERVER: str = ""  # Set via KB_DB_SERVER environment variable (defaults to DB_SERVER if not set)
    KB_DB_NAME: str = ""  # Set via KB_DB_NAME environment variable (e.g., "regulatory_data_mart" - the regulatory data mart database name)
    KB_DB_USERNAME: str = ""  # Set via KB_DB_USERNAME (defaults to DB_USERNAME if not set)
    KB_DB_PASSWORD: str = ""  # Set via KB_DB_PASSWORD (defaults to DB_PASSWORD if not set)
    KB_DB_DRIVER: str = "ODBC Driver 17 for SQL Server"  # Same driver as main DB
    
    # CORS
    # NOTE: Defaults are for development. In production, set CORS_ORIGINS via environment variable (comma-separated).
    CORS_ORIGINS: List[str] = ["http://localhost:3000", "http://localhost:5173"]  # Dev defaults
    ALLOWED_HOSTS: List[str] = ["*"]
    
    # Query Settings
    MAX_QUERY_ROWS: int = 1000  # Limit query results
    QUERY_TIMEOUT: int = 30  # seconds (SQL Server may need more time)
    
    # Insight Agent Settings
    INSIGHT_ENABLED: bool = True  # Master switch to enable/disable insight generation entirely
    INSIGHT_MIN_ROWS: int = 2 # Minimum rows required to generate visualizations
    INSIGHT_DRILLDOWN_ENABLED: bool = True  # Enable auto drill-down "why" analysis
    INSIGHT_DRILLDOWN_MAX_QUERIES: int = 3  # Max drill-down queries per insight
    INSIGHT_DRILLDOWN_TIMEOUT: int = 5  # Seconds timeout per drill-down query

    # LLM Response Caching
    CACHE_ENABLED: bool = True  # Enable in-memory LLM response caching
    CACHE_SQL_TTL: int = 3600  # TTL for SQL generation cache (seconds, default 1 hour)
    CACHE_INSIGHT_TTL: int = 1800  # TTL for insight cache (seconds, default 30 min)
    CACHE_ROUTING_TTL: int = 3600  # TTL for routing decision cache (seconds, default 1 hour)
    CACHE_MAX_SIZE: int = 256  # Max entries per cache

    # Data Masking
    DATA_MASKING_ENABLED: bool = True  # Enable PII/financial data masking before LLM calls
    DATA_MASKING_CATEGORIES: str = "pii,financial,regulatory,legal,quasi_pii"  # Comma-separated categories to mask
    
    # BIU SPOC Contact Information
    # NOTE: These are generic defaults. Configure via environment variables for production.
    BIU_SPOC_NAME: str = "BIU Support Team"
    BIU_SPOC_EMAIL: str = "biu.support@bank.com"  # Generic default, configure via env var
    BIU_SPOC_PHONE: str = "+91-22-2425-2525"
    BIU_SPOC_EXTENSION: str = "Ext. 1234"
    
    # Data Freshness Threshold (days)
    # Only ask about data freshness if lag_days exceeds this threshold
    DATA_FRESHNESS_THRESHOLD_DAYS: int = 3  # Default: 3 days
    
    # Vector Knowledge Base Configuration
    VECTOR_DB_PATH: str = "data/vector_db"  # Path to ChromaDB storage (relative to backend directory)
    KNOWLEDGE_BASE_COLLECTION: str = "ccm_knowledge_base"  # ChromaDB collection name
    EMBEDDING_MODEL: str = "text-embedding-ada-002"  # Azure OpenAI embedding model
    EMBEDDING_DEPLOYMENT: str = "text-embedding-ada-002"  # Azure OpenAI embedding deployment
    KNOWLEDGE_CHUNK_SIZE: int = 1000  # Characters per chunk
    KNOWLEDGE_CHUNK_OVERLAP: int = 200  # Overlap between chunks
    MAX_RETRIEVAL_RESULTS: int = 5  # Max number of knowledge chunks to retrieve
    
    # Semantic Layer Configuration
    SEMANTIC_LAYER_ENABLED: bool = True  # Enable/disable semantic layer integration
    SEMANTIC_LAYER_PATH: str = "semantic_layer/loan_analytics"  # Path to YAML files (relative to backend dir)
    SEMANTIC_LAYER_MAX_CONTEXT_CHARS: int = 15000  # Max chars for Tier 2 resolved context per query (increased to accommodate 60+ joins)
    
    # Prompt Configuration
    PROMPTS_FILE: str = "app/prompts/prompts.json"  # Path to prompts JSON file (relative to backend directory)
    
    # SQL Agent Configuration
    # Comma-separated list of allowed tables for SQL agent (empty = all tables)
    # Example: "table1,table2,table3" or "" for all tables
    SQL_AGENT_ALLOWED_TABLES: str = ""  # Empty = allow all tables, or specify comma-separated list
    
    # Audit Column Names (for data freshness checks)
    # These are common audit column names used across tables
    # Comma-separated list, checked in order of preference
    AUDIT_COLUMNS: str = "LAST_UPDATED_TS,INSERTED_ON,UPDATED_DATE,CREATED_DATE,MODIFIED_DATE"  # Common audit column names
    
    # ============================================
    # Conversation Memory Configuration
    # ============================================
    # Maximum number of messages to retrieve from conversation history
    MEMORY_MAX_HISTORY: int = 10
    # How long a session is valid in hours (messages older than this are considered expired)
    MEMORY_SESSION_TIMEOUT_HOURS: int = 24
    
    # ============================================
    # SSO/IAM Authentication Configuration
    # ============================================
    # Feature flag: Set to True to enable SSO, False for username/password auth
    SSO_ENABLED: bool = False
    
    # SSO Type: "oauth2_oidc", "saml", "proxy", or "legacy" (username/password)
    SSO_TYPE: str = Field(
        default="legacy",
        validation_alias=AliasChoices("SSO_TYPE", "AUTH_TYPE")
    )
    
    # OAuth2/OIDC Settings (for Azure AD, Okta, Auth0, etc.)
    SSO_AUTHORITY: str = ""  # e.g., "https://login.microsoftonline.com/{tenant-id}"
    SSO_CLIENT_ID: str = ""
    SSO_CLIENT_SECRET: str = ""
    SSO_AUDIENCE: str = ""  # API audience/identifier
    SSO_JWKS_URL: str = ""  # JWKS endpoint for token validation
    SSO_REDIRECT_URI: str = ""  # Callback URL after SSO login
    SSO_SCOPE: str = "openid profile email"  # OAuth2 scopes
    
    # SAML Settings (for SAML 2.0 providers)
    SAML_ENTITY_ID: str = ""  # Service Provider Entity ID
    SAML_SSO_URL: str = ""  # IdP SSO URL
    SAML_CERT_PATH: str = ""  # Path to IdP certificate
    
    # Reverse Proxy Authentication (for Nginx/Apache SSO)
    PROXY_AUTH_HEADER_USER: str = "X-Remote-User"  # Header containing username
    PROXY_AUTH_HEADER_EMAIL: str = "X-Remote-Email"  # Header containing email
    PROXY_AUTH_HEADER_GROUPS: str = "X-Remote-Groups"  # Header containing groups/roles
    
    # Role Mapping (maps SSO roles to application roles)
    # Format: "sso_role1:app_role1,sso_role2:app_role2"
    SSO_ROLE_MAPPING: str = "admin:admin,approver:approver,user:user"
    
    # Token Validation
    SSO_TOKEN_VALIDATION_ENABLED: bool = True  # Validate tokens on each request
    SSO_TOKEN_CACHE_TTL: int = 300  # Cache validated tokens for 5 minutes
    
    class Config:
        env_file = ".env"
        case_sensitive = True


settings = Settings()

