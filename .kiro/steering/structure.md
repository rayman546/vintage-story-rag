# Project Structure

## Directory Organization

```
vintage-story-rag/
├── .kiro/                          # Kiro IDE configuration
│   ├── steering/                   # AI assistant guidance rules
│   └── specs/                      # Project specifications
├── wiki_data/                      # Generated wiki content (gitignored)
│   └── vs_wiki_articles.jsonl     # Processed wiki articles
├── chroma_vs_wiki/                 # Vector database storage (gitignored)
├── venv/                           # Python virtual environment (gitignored)
├── requirements.txt                # Python dependencies with pinned versions
├── Makefile                        # Build automation and common tasks
├── download_wiki.py                # Wiki data acquisition and processing
├── ingest.py                       # Vector embedding creation pipeline
├── query_engine.py                 # Core RAG query processing engine
├── cli.py                          # Command-line interface
├── app.py                          # FastAPI web server and UI
└── VINTAGE_STORY_RAG_SPECIFICATION.md  # Complete project specification
```

## Core Components

### Data Processing Layer
- **`download_wiki.py`**: Downloads and cleans Vintage Story wiki XML dump
- **`ingest.py`**: Creates optimized vector embeddings with ChromaDB

### Query Processing Layer  
- **`query_engine.py`**: Main RAG pipeline with retrieval and reranking
- **`cli.py`**: Command-line interface for developer workflows
- **`app.py`**: Web interface and REST API endpoints

### Configuration Files
- **`requirements.txt`**: Pinned Python dependencies for reproducible builds
- **`Makefile`**: Automation for setup, ingestion, and serving
- **`.kiro/`**: IDE configuration and project specifications

## File Naming Conventions

- **Snake_case**: All Python files use lowercase with underscores
- **Descriptive names**: Files clearly indicate their primary function
- **Component separation**: Each major component gets its own module
- **Generated data**: Stored in dedicated directories (wiki_data/, chroma_vs_wiki/)

## Code Organization Patterns

### Module Structure
- Single responsibility per module
- Clear separation between data processing, retrieval, and generation
- Shared utilities kept minimal and focused

### Class Design
- **VintageStoryWikiProcessor**: Handles wiki data acquisition and cleaning
- **VintageStoryRAGIngester**: Manages embedding creation and vector storage
- **VintageStoryQueryEngine**: Orchestrates complete RAG pipeline

### Configuration Management
- Environment-specific settings in dedicated sections
- Hardcoded paths avoided in favor of configurable defaults
- Clear separation between development and production settings

## Development Workflow

1. **Setup**: `make setup` for complete environment preparation
2. **Development**: Individual components can be run and tested separately
3. **Testing**: `make test` runs standard query validation
4. **Serving**: `make serve` starts the web interface for user testing

## Data Flow Architecture

```
Wiki XML → Clean Text → Chunks → Embeddings → Vector Store
                                                    ↓
User Query → Query Expansion → Retrieval → Reranking → LLM → Answer
```

Each stage is implemented as a separate, testable component with clear interfaces.