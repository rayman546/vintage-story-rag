# Technology Stack

## Core Technologies

- **Python 3.11+**: Primary development language
- **LM Studio**: Local LLM runtime with OpenAI-compatible API
- **Qwen3-4B-Instruct**: Local language model for answer generation
- **ChromaDB**: Vector database for persistent embedding storage
- **LangChain**: RAG orchestration and document processing
- **FastAPI**: Web framework for REST API and UI
- **sentence-transformers**: Embedding models and reranking

## Key Libraries

```txt
chromadb==0.4.22
langchain==0.1.0
langchain-community==0.0.13
sentence-transformers==2.2.2
fastapi==0.108.0
uvicorn==0.25.0
requests==2.31.0
tqdm==4.66.1
beautifulsoup4==4.12.2
lxml==4.9.3
numpy==1.24.3
openai==1.6.1
```

## Build System

Uses **Make** for automation with the following targets:

### Common Commands

```bash
# Full setup pipeline
make setup

# Individual steps
make install    # Create venv and install dependencies
make download   # Download and process wiki data
make ingest     # Create vector embeddings
make serve      # Start web interface on localhost:8080

# Development
make test       # Run test queries
make clean      # Remove generated files
```

### Manual Commands

```bash
# Activate environment
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# CLI usage
python cli.py "How do I make steel?"
python cli.py --verbose "What animals can I domesticate?"

# Start web server
python app.py
```

## Architecture Patterns

- **Pipeline Architecture**: Data flows through distinct processing stages
- **Offline-first Design**: No external dependencies after setup
- **Modular Components**: Separate concerns for ingestion, retrieval, and generation
- **API-first**: REST endpoints with OpenAPI documentation

## Performance Targets

- **Response Time**: <100ms average query latency
- **Accuracy**: 85% helpful answers on diverse test questions
- **Resource Usage**: 8GB RAM minimum, 16GB recommended
- **Storage**: ~3GB total (wiki data + vector store)