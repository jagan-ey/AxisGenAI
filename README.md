# GenAI CCM — AI-Powered Loan Analytics Platform

A **"Talk to Data"** platform that enables natural-language querying of loan portfolio data. Users ask questions in plain English; the system translates them into SQL, executes against a SQL Server data warehouse, and returns results with AI-generated visualizations and business insights.

Built for banking and financial services teams to monitor **NPA, delinquency, collections, provisioning, origination**, and other loan metrics without writing SQL.

---

## Features

- **Multi-Agent Architecture** — Orchestrator routes queries through specialized agents (SQL generation, validation, follow-up clarification, insight generation, conversational handling).
- **Natural Language to SQL** — LLM-powered T-SQL generation with schema awareness and automatic error correction.
- **Semantic Layer** — YAML-based metric/dimension definitions, certified KPIs (GNPA%, NNPA%, PCR, etc.), glossary, and validation rules for deterministic context resolution.
- **AI Insights & Drill-Down** — Auto-generated business insights with chart recommendations and WHY analysis.
- **Data Masking** — PII and financial data masking before LLM calls (mask on send, unmask on receive).
- **Vector Knowledge Base** — ChromaDB + Sentence-Transformers for semantic search over schema documentation and business rules.
- **LLM Response Caching** — In-memory TTL cache to avoid redundant LLM calls.
- **Conversation Memory** — Database-backed conversation history with token usage tracking and session management.
- **SSO Authentication** — OAuth2/OIDC, SAML, reverse proxy auth, and legacy username/password. Role-based access (admin, approver, user).
- **Report Approval Workflow** — Submit reports for approval, track status.
- **Report Scheduling** — Daily/weekly/monthly recurring report generation.
- **Predefined Queries** — Curated high-accuracy canned queries for common analytics questions.
- **Speech-to-Text** — Voice input for natural-language queries.
- **Dual LLM Support** — Azure OpenAI (GPT-4o-mini) and Google Gemini (gemini-1.5-pro).

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────────────────┐
│                                     FRONTEND                                        │
│                            React 18 + Vite + Chart.js                               │
│                                                                                     │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌────────────────────────┐   │
│  │    Login /    │  │    Chat      │  │   Chart      │  │  Approvals Dashboard   │   │
│  │     SSO      │  │  Interface   │  │  Renderer    │  │  + Report Scheduling   │   │
│  └──────────────┘  └──────────────┘  └──────────────┘  └────────────────────────┘   │
│                           │  Speech-to-Text                                          │
└───────────────────────────┼──────────────────────────────────────────────────────────┘
                            │  HTTP / REST (Axios)
                            ▼
┌───────────────────────────────────────────────────────────────────────────────────────┐
│                              NGINX (Production)                                       │
│                     Reverse Proxy · SPA Routing · Gzip · TLS                          │
└───────────────────────────┬───────────────────────────────────────────────────────────┘
                            │  /api/*
                            ▼
┌───────────────────────────────────────────────────────────────────────────────────────┐
│                         BACKEND — FastAPI (Python 3.11)                                │
│                                                                                       │
│  ┌─────────────────────────────────────────────────────────────────────────────────┐  │
│  │                            API Layer (Uvicorn)                                  │  │
│  │   /api/auth/*    /api/chat/ask    /api/reports/*    /api/health                 │  │
│  └────────┬──────────────┬───────────────┬─────────────────────────────────────────┘  │
│           │              │               │                                            │
│           ▼              ▼               ▼                                            │
│  ┌──────────────┐  ┌───────────────────────────────────────────┐  ┌──────────────┐   │
│  │   Auth /     │  │          MULTI-AGENT ORCHESTRATION        │  │   Report     │   │
│  │   SSO        │  │                                           │  │   Approval   │   │
│  │  Service     │  │  ┌─────────────────────────────────────┐  │  │   & Sched.   │   │
│  └──────────────┘  │  │       Orchestrator Agent            │  │  └──────────────┘   │
│                    │  │  (Routes: predefined → SQL → conv.) │  │                     │
│                    │  └──────────┬──────────┬────────────────┘  │                     │
│                    │             │          │                   │                     │
│                    │     ┌───────┴──┐  ┌────┴──────────┐       │                     │
│                    │     ▼          ▼  ▼               ▼       │                     │
│                    │  ┌────────┐ ┌──────────┐ ┌─────────────┐  │                     │
│                    │  │Follow- │ │Multi-Agent│ │Conversation-│  │                     │
│                    │  │Up Agent│ │SQL Service│ │  al Agent   │  │                     │
│                    │  │(Clarif)│ │           │ │ (Non-SQL)   │  │                     │
│                    │  └────────┘ │ ┌───────┐│ └─────────────┘  │                     │
│                    │             │ │SQL    ││                   │                     │
│                    │             │ │Maker  ││                   │                     │
│                    │             │ │Agent  ││                   │                     │
│                    │             │ └───┬───┘│                   │                     │
│                    │             │     ▼    │                   │                     │
│                    │             │ ┌───────┐│                   │                     │
│                    │             │ │SQL    ││                   │                     │
│                    │             │ │Valid. ││                   │                     │
│                    │             │ │Agent  ││                   │                     │
│                    │             │ └───────┘│                   │                     │
│                    │             └─────┬────┘                   │                     │
│                    │                   ▼                        │                     │
│                    │            ┌─────────────┐                │                     │
│                    │            │Insight Agent │                │                     │
│                    │            │(Charts + WHY)│                │                     │
│                    │            └──────────────┘                │                     │
│                    └───────────────────────────────────────────┘                     │
│                                                                                       │
│  ┌──────────────────────────────── SERVICES ──────────────────────────────────────┐   │
│  │                                                                                │   │
│  │  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐ ┌───────────────────────┐ │   │
│  │  │  Semantic     │ │  Data        │ │  LLM         │ │  Conversation         │ │   │
│  │  │  Layer        │ │  Masking     │ │  Cache       │ │  Memory               │ │   │
│  │  │  Service      │ │  Service     │ │  Service     │ │  Service              │ │   │
│  │  └──────┬───────┘ └──────────────┘ └──────────────┘ └───────────────────────┘ │   │
│  │         │                                                                      │   │
│  │  ┌──────┴───────┐ ┌──────────────┐ ┌──────────────┐ ┌───────────────────────┐ │   │
│  │  │  Schema       │ │  Prompt      │ │  Predefined  │ │  Vector Knowledge     │ │   │
│  │  │  Helper       │ │  Loader      │ │  Queries     │ │  Base (ChromaDB)      │ │   │
│  │  └──────────────┘ └──────────────┘ └──────────────┘ └───────────────────────┘ │   │
│  └────────────────────────────────────────────────────────────────────────────────┘   │
│                                                                                       │
│  ┌──────────────────────────────── LLM FACTORY ──────────────────────────────────┐   │
│  │            ┌──────────────────┐         ┌──────────────────┐                  │   │
│  │            │  Azure OpenAI    │         │  Google Gemini   │                  │   │
│  │            │  (GPT-4o-mini)   │         │  (gemini-1.5-pro)│                  │   │
│  │            └──────────────────┘         └──────────────────┘                  │   │
│  └────────────────────────────────────────────────────────────────────────────────┘   │
└──────────────┬────────────────────────────────────┬───────────────────────────────────┘
               │                                    │
               ▼                                    ▼
┌──────────────────────────────┐  ┌──────────────────────────────────────────────────────┐
│      SQL Server (ODBC)       │  │              Semantic Layer (YAML)                    │
│                              │  │                                                      │
│  ┌────────────────────────┐  │  │  ┌───────────┐ ┌────────┐ ┌───────┐ ┌────────────┐  │
│  │   Dimension Tables     │  │  │  │Dimensions │ │Metrics │ │ KPIs  │ │  Glossary  │  │
│  │   DIM_CUSTOMER         │  │  │  │ (9 files) │ │(7 cat.)│ │ (16)  │ │  (25+ def) │  │
│  │   DIM_LOAN_ACCOUNT     │  │  │  └───────────┘ └────────┘ └───────┘ └────────────┘  │
│  │   DIM_PRODUCT ...      │  │  │  ┌───────────┐ ┌─────────────┐ ┌────────────────┐   │
│  ├────────────────────────┤  │  │  │  Joins    │ │  Query      │ │  Validation    │   │
│  │   Fact Tables          │  │  │  │           │ │  Templates  │ │  Rules         │   │
│  │   FACT_LOAN_DAILY_*    │  │  │  └───────────┘ └─────────────┘ └────────────────┘   │
│  │   FACT_NPA_EVENT       │  │  │                                                      │
│  │   FACT_DPD_HISTORY ... │  │  └──────────────────────────────────────────────────────┘
│  ├────────────────────────┤  │
│  │   App Tables           │  │  ┌──────────────────────────────────────────────────────┐
│  │   users                │  │  │         ChromaDB (Vector Store)                       │
│  │   conversation_history │  │  │   Schema docs · Column definitions · Business rules  │
│  │   predefined_queries   │  │  │   Sentence-Transformers (all-MiniLM-L6-v2)           │
│  │   approval_requests    │  │  └──────────────────────────────────────────────────────┘
│  │   scheduled_reports    │  │
│  └────────────────────────┘  │
└──────────────────────────────┘
```

### Request Flow

```
User Question ──► Frontend ──► /api/chat/ask
                                     │
                          ┌──────────▼──────────┐
                          │  Data Masking (PII)  │
                          └──────────┬──────────┘
                                     ▼
                          ┌─────────────────────┐
                          │  Orchestrator Agent  │──── Predefined query match? ──► Return cached result
                          └──────────┬──────────┘
                                     │
                    ┌────────────────┼────────────────┐
                    ▼                ▼                ▼
             ┌────────────┐  ┌─────────────┐  ┌──────────────┐
             │ Follow-Up  │  │ SQL Maker   │  │Conversational│
             │   Agent    │  │   Agent     │  │    Agent     │
             │(ambiguous?)│  │(NL → T-SQL) │  │ (non-SQL)    │
             └─────┬──────┘  └──────┬──────┘  └──────────────┘
                   │                │
                   ▼                ▼
          clarification      ┌─────────────┐
           questions         │SQL Validator │
                             │   Agent     │
                             └──────┬──────┘
                                    ▼
                             ┌─────────────┐
                             │Execute on DB │
                             └──────┬──────┘
                                    ▼
                             ┌─────────────┐
                             │Insight Agent │
                             │Charts + WHY  │
                             └──────┬──────┘
                                    ▼
                          ┌──────────────────┐
                          │ Data Unmasking   │
                          └────────┬─────────┘
                                   ▼
                          Response + Charts + Insights ──► Frontend
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| **Backend** | Python 3.11, FastAPI, Uvicorn, SQLAlchemy, LangChain |
| **Frontend** | React 18, Vite, Chart.js, Axios |
| **Database** | Microsoft SQL Server (ODBC Driver 17) |
| **LLM Providers** | Azure OpenAI (GPT-4o-mini), Google Gemini (gemini-1.5-pro) |
| **Vector Store** | ChromaDB, Sentence-Transformers (all-MiniLM-L6-v2) |
| **Auth** | JWT, bcrypt, SSO (OAuth2/OIDC, SAML) |
| **Infrastructure** | Docker, Nginx |

---

## Project Structure

```
loans/
├── backend/
│   ├── app/
│   │   ├── api/              # FastAPI route handlers
│   │   │   ├── auth.py       # Authentication endpoints
│   │   │   ├── chat.py       # Main chat/query endpoint
│   │   │   ├── health.py     # Health check
│   │   │   └── reports.py    # Approval & scheduling endpoints
│   │   ├── core/             # Configuration & infrastructure
│   │   │   ├── config.py     # Environment-driven settings
│   │   │   ├── database.py   # SQLAlchemy engine & sessions
│   │   │   ├── llm_factory.py # LLM provider factory
│   │   │   └── auth_middleware.py
│   │   ├── database/
│   │   │   └── schema.py     # Data warehouse schema definitions
│   │   ├── models/           # SQLAlchemy ORM models
│   │   ├── prompts/          # LLM prompt templates (JSON)
│   │   └── services/         # Business logic & agents
│   │       ├── orchestrator_agent.py      # Query routing
│   │       ├── sql_maker_agent.py         # NL-to-SQL generation
│   │       ├── sql_validator_agent.py     # SQL correction
│   │       ├── multi_agent_sql.py         # Primary + fallback SQL
│   │       ├── insight_agent.py           # Charts & insights
│   │       ├── followup_agent.py          # Clarification questions
│   │       ├── conversational_agent.py    # Non-SQL queries
│   │       ├── semantic_layer_service.py  # Semantic context resolution
│   │       ├── data_masking_service.py    # PII/financial masking
│   │       ├── vector_knowledge_base.py   # ChromaDB semantic search
│   │       ├── memory_service.py          # Conversation history
│   │       ├── llm_cache.py              # Response caching
│   │       └── sso_auth.py              # SSO authentication
│   ├── data/vector_db/       # ChromaDB persistent storage
│   ├── scripts/              # Utility scripts
│   ├── semantic_layer/       # YAML-based semantic definitions
│   │   └── loan_analytics/
│   │       ├── dimensions/   # Dimension definitions (9 files)
│   │       ├── metrics/      # Metric definitions (7 categories)
│   │       ├── joins/        # Join definitions
│   │       ├── kpis.yaml     # 16 certified KPIs
│   │       ├── glossary.yaml # Banking term glossary
│   │       ├── query_templates.yaml
│   │       ├── validation_rules.yaml
│   │       └── access_control.yaml
│   ├── Dockerfile
│   ├── entrypoint.sh
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── components/       # React UI components
│   │   ├── contexts/         # Theme & user context providers
│   │   ├── services/         # API client & SSO service
│   │   └── App.jsx
│   ├── Dockerfile
│   ├── nginx.conf
│   ├── package.json
│   └── vite.config.js
└── loans_db.bak              # SQL Server database backup
```

---

## Prerequisites

- **Python** 3.11+
- **Node.js** 18+
- **SQL Server** with ODBC Driver 17
- **Azure OpenAI** API key (or Google Gemini API key)

---

## Environment Variables

Create a `.env` file in the `backend/` directory:

```env
# ── LLM Provider ─────────────────────────────────────────
LLM_PROVIDER=azure                          # azure | gemini

# Azure OpenAI
AZURE_OPENAI_API_KEY=your-key
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_CHAT_DEPLOYMENT=gpt-4o-mini
AZURE_OPENAI_API_VERSION=2025-01-01-preview

# Google Gemini (alternative)
# GEMINI_API_KEY=your-key
# GEMINI_MODEL=gemini-1.5-pro

# ── Database ─────────────────────────────────────────────
DB_SERVER=your-server
DB_NAME=your-database
DB_USERNAME=your-username
DB_PASSWORD=your-password
DB_DRIVER=ODBC Driver 17 for SQL Server

# ── Knowledge Base DB (optional, falls back to main DB) ──
# KB_DB_SERVER=
# KB_DB_NAME=
# KB_DB_USERNAME=
# KB_DB_PASSWORD=

# ── Application ──────────────────────────────────────────
CORS_ORIGINS=http://localhost:3000,http://localhost:5173
DATA_MASKING_ENABLED=True
SEMANTIC_LAYER_ENABLED=True
INSIGHT_ENABLED=True
INSIGHT_DRILLDOWN_ENABLED=True
CACHE_ENABLED=True
VECTOR_DB_PATH=data/vector_db
SEMANTIC_LAYER_PATH=semantic_layer/loan_analytics

# ── Authentication ───────────────────────────────────────
SSO_ENABLED=False
SSO_TYPE=legacy                             # oauth2_oidc | saml | proxy | legacy
# SSO_AUTHORITY=
# SSO_CLIENT_ID=
# SSO_CLIENT_SECRET=

# ── Conversation Memory ──────────────────────────────────
MEMORY_MAX_HISTORY=10
MEMORY_SESSION_TIMEOUT_HOURS=24
```

---

## Getting Started

### Backend

```bash
cd backend

# Create virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/macOS

# Install dependencies
pip install -r requirements.txt

# Seed initial users
python scripts/seed_users.py

# Build vector knowledge base
python scripts/build_knowledge_base.py

# Start the server
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

API docs available at: `http://localhost:8000/api/docs`

### Frontend

```bash
cd frontend

# Install dependencies
npm install

# Start dev server (proxies API to localhost:8000)
npm run dev
```

App available at: `http://localhost:3000`

### Database Setup

Restore the included `loans_db.bak` to your SQL Server instance. This contains the star-schema data warehouse with dimension and fact tables for loan analytics.

---

## Docker

### Backend

```bash
cd backend
docker build -t genai-ccm-backend .
docker run -p 8000:8000 --env-file .env genai-ccm-backend
```

### Frontend

```bash
cd frontend
docker build -t genai-ccm-frontend .
docker run -p 80:80 genai-ccm-frontend
```

The entrypoint script automatically seeds users and builds the vector knowledge base on first run.

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Health check |
| `POST` | `/api/auth/login` | User login |
| `POST` | `/api/auth/users` | Create user |
| `GET` | `/api/auth/users` | List users |
| `GET` | `/api/auth/users/{id}` | Get user by ID |
| `POST` | `/api/chat/ask` | Main chat — natural language query |
| `POST` | `/api/reports/send-approval` | Submit report for approval |
| `POST` | `/api/reports/schedule` | Schedule recurring report |
| `GET` | `/api/reports/schedules` | List scheduled reports |
| `GET` | `/api/reports/approvers` | List available approvers |
| `GET` | `/api/reports/approvals` | List approval requests |

---

## Data Warehouse Schema

The database follows a **star schema** with:

**Dimension Tables:** `DIM_CUSTOMER`, `DIM_LOAN_ACCOUNT`, `DIM_PRODUCT`, `DIM_BRANCH`, `DIM_CHANNEL`, `DIM_DATE`, `DIM_REGULATORY_CLASSIFICATION`, `DIM_CUSTOMER_CREDIT_PROFILE`, `DIM_COLLATERAL_TYPE`

**Fact Tables:** `FACT_LOAN_DAILY_SNAPSHOT`, `FACT_LOAN_APPLICATION`, `FACT_DPD_HISTORY`, `FACT_NPA_EVENT`, `FACT_PROVISIONING_SNAPSHOT`, `FACT_PAYMENT_TRANSACTION`, `FACT_COLLECTION_ACTIVITY`, `FACT_PROMISE_TO_PAY`, `FACT_LTV_SNAPSHOT`, `FACT_WRITE_OFF_EVENT`, `FACT_SETTLEMENT_EVENT`, `FACT_RECOVERY_TRANSACTION`, `FACT_CAM_RISK_SCORE`, `FACT_APPLICATION_DECISION`, `FACT_INTEREST_ACCRUAL_SNAPSHOT`, `FACT_COLLATERAL_VALUATION_SNAPSHOT`, `FACT_GL_LOAN_BALANCE_SNAPSHOT`, `FACT_CUSTOMER_EXPOSURE_SNAPSHOT`, `FACT_REPAYMENT_SCHEDULE`, `FACT_COLLATERAL_MASTER`

All dimension tables use **SCD Type 2** with `is_current` flags.

---

## Semantic Layer

The YAML-based semantic layer under `backend/semantic_layer/loan_analytics/` provides:

- **Certified KPIs** — GNPA%, NNPA%, Provision Coverage Ratio, Approval Rate, Delinquency Rate, and 11 more
- **Dimensions** — Branch, Channel, Customer, Product, Time, Credit Profile, Regulatory Classification, etc.
- **Metrics** — Organized by domain: collateral, collections, delinquency, origination, provisioning, risk, servicing
- **Glossary** — 25+ banking terms with definitions and synonyms
- **Query Templates** — Reusable SQL patterns for common analytics
- **Validation Rules** — Ensures correct SQL generation (e.g., required joins, filters)
- **Access Control** — Role-based data access policies

---

## Utility Scripts

| Script | Purpose |
|---|---|
| `scripts/seed_users.py` | Seed initial users into the database |
| `scripts/build_knowledge_base.py` | Build ChromaDB vector knowledge base from schema |
| `scripts/create_conversation_history_table.py` | Create conversation history table |
| `scripts/reset_passwords.py` | Reset user passwords |
| `scripts/test_gemini.py` | Test Gemini LLM connectivity |

---

## License

Proprietary — Internal use only.
