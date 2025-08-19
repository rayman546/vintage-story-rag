# Design Document

## Overview

The Vintage Story Wiki RAG System is designed as a modular, offline-first application that transforms the entire Vintage Story Wiki into an intelligent question-answering system. The architecture leverages modern RAG best practices including optimized chunking strategies, reranking pipelines, and local LLM inference to provide fast, accurate responses without external dependencies.

The system follows a pipeline architecture where wiki content flows through distinct processing stages: data acquisition → text processing → chunking → embedding → vector storage → retrieval → reranking → answer generation. Each component is designed for optimal performance while maintaining complete offline operation.

## Architecture

```mermaid
graph TB
    subgraph "Data Ingestion Layer"
        A[Wiki XML Dump] --> B[WikiExtractor]
        B --> C[Text Cleaner]
        C --> D[JSONL Articles]
    end
    
    subgraph "Processing Layer"
        D --> E[Recursive Text Splitter]
        E --> F[Document Chunks]
        F --> G[Embedding Model]
        G --> H[Vector Embeddings]
    end
    
    subgraph "Storage Layer"
        H --> I[ChromaDB Vector Store]
        I --> J[Persistent Storage]
    end
    
    subgraph "Query Processing Layer"
        K[User Query] --> L[Query Expander]
        L --> M[Similarity Search]
        J --> M
        M --> N[Retrieved Documents]
        N --> O[Cross-Encoder Reranker]
        O --> P[Top-K Results]
    end
    
    subgraph "Generation Layer"
        P --> Q[Context Assembly]
        Q --> R[LM Studio API]
        R --> S[Qwen3-4B Model]
        S --> T[Generated Answer]
    end
    
    subgraph "Interface Layer"
        T --> U[CLI Interface]
        T --> V[FastAPI Web Server]
        V --> W[Web UI]
    end
```

## Components and Interfaces

### 1. Wiki Data Processor (`download_wiki.py`)

**Purpose**: Downloads and processes the complete Vintage Story Wiki dump into clean, structured format.

**Key Methods**:
- `download_wiki_dump()`: Fetches XML dump from wiki.vintagestory.at
- `clean_wiki_text(raw_text)`: Removes wiki markup, templates, and formatting
- `process_dump_to_jsonl(xml_file)`: Converts XML to structured JSONL format

**Design Decisions**:
- Uses BeautifulSoup for robust HTML/XML parsing
- Filters articles shorter than 100 characters to remove stubs
- Preserves metadata (title, URL) for source attribution
- JSONL format chosen for streaming processing and memory efficiency

### 2. RAG Ingestion Engine (`ingest.py`)

**Purpose**: Transforms cleaned wiki articles into optimized vector embeddings using research-backed chunking strategies.

**Key Components**:
- **Text Splitter**: RecursiveCharacterTextSplitter with 400-character chunks and 50-character overlap
- **Embedding Model**: all-MiniLM-L6-v2 with normalized embeddings (384 dimensions)
- **Vector Store**: ChromaDB with persistent storage

**Design Rationale**:
Based on 2024 research findings, recursive character splitting with 400-token chunks and minimal overlap provides the optimal balance of semantic coherence and retrieval precision. The all-MiniLM-L6-v2 model offers excellent performance-to-size ratio for domain-specific content.

**Chunking Strategy**:
```python
RecursiveCharacterTextSplitter(
    chunk_size=400,
    chunk_overlap=50,  # 12.5% overlap for context preservation
    separators=["\n\n", "\n", ". ", " ", ""],
    keep_separator=True
)
```

### 3. Query Engine (`query_engine.py`)

**Purpose**: Orchestrates the complete RAG pipeline from query to answer generation.

**Pipeline Architecture**:
1. **Query Expansion**: Domain-specific term expansion for Vintage Story concepts
2. **Vector Retrieval**: Similarity search retrieving top-10 candidates
3. **Reranking**: Cross-encoder model selecting top-5 most relevant chunks
4. **Context Assembly**: Structured prompt creation with source attribution
5. **Answer Generation**: LM Studio API call with optimized parameters

**Reranking Implementation**:
Uses `cross-encoder/ms-marco-MiniLM-L-6-v2` for precision improvement. Research shows reranking can improve answer quality by 15-20% compared to similarity search alone.

**LLM Integration**:
- **Model**: Qwen3-4B-Instruct (optimal reasoning-to-efficiency ratio)
- **Parameters**: Temperature 0.7, max_tokens 500, top_p 0.8
- **API**: OpenAI-compatible interface via LM Studio

### 4. Interface Layer

**CLI Interface (`cli.py`)**:
- Simple command-line tool for quick queries
- Verbose mode showing sources and confidence scores
- Designed for developer workflows and automation

**Web Interface (`app.py`)**:
- FastAPI-based REST API with automatic documentation
- Clean HTML interface for non-technical users
- Real-time query processing with JSON responses
- Health check endpoints for monitoring

## Data Models

### Article Model
```python
{
    "title": str,           # Article title from wiki
    "text": str,            # Cleaned article content
    "url": str,             # Original wiki URL
    "source": "vintage_story_wiki"
}
```

### Chunk Model
```python
{
    "page_content": str,    # Chunk text content
    "metadata": {
        "title": str,       # Source article title
        "url": str,         # Source article URL
        "source": str,      # Always "vintage_story_wiki"
        "chunk_id": str     # Unique chunk identifier
    }
}
```

### Query Response Model
```python
{
    "answer": str,          # Generated response
    "sources": List[Dict],  # Source article metadata
    "confidence": str,      # "high", "medium", or "low"
    "retrieval_time": float # Response time in seconds
}
```

## Error Handling

### Graceful Degradation Strategy

**LM Studio Connection Failures**:
- Retry logic with exponential backoff
- Clear error messages indicating service unavailability
- Fallback to retrieval-only mode showing raw chunks

**Vector Store Issues**:
- Automatic persistence verification on startup
- Rebuild suggestions for corrupted indices
- Graceful handling of missing collections

**Query Processing Errors**:
- Input validation for query length and content
- Timeout handling for long-running operations
- Structured error responses with actionable guidance

### Logging and Monitoring

**Performance Metrics**:
- Query response times (target: <100ms average)
- Retrieval accuracy scores
- LLM generation latency
- Memory usage patterns

**Error Tracking**:
- Structured logging with severity levels
- Query failure categorization
- System resource monitoring

## Testing Strategy

### Unit Testing
- **Text Processing**: Verify wiki markup cleaning and article extraction
- **Chunking Logic**: Validate chunk sizes, overlap, and metadata preservation
- **Embedding Generation**: Test vector dimensions and normalization
- **Query Expansion**: Verify domain-specific term mapping

### Integration Testing
- **End-to-End Pipeline**: Complete query-to-answer workflows
- **API Endpoints**: REST API functionality and error handling
- **Vector Store Operations**: CRUD operations and persistence
- **LM Studio Integration**: API communication and response parsing

### Performance Testing
- **Latency Benchmarks**: Sub-100ms retrieval target validation
- **Throughput Testing**: Concurrent query handling
- **Memory Usage**: Resource consumption under load
- **Accuracy Evaluation**: Answer quality assessment with test question set

### Test Data Strategy
**Curated Question Set**: 50 diverse questions covering:
- Crafting recipes (steel production, tool making)
- Game mechanics (hunger, temperature, seasons)
- Resource gathering (mining, foraging, hunting)
- Animal husbandry (domestication, breeding)
- World generation (ore distribution, biomes)

**Success Criteria**:
- 85% of answers judged "helpful" by domain experts
- Average response time under 100ms
- 99.9% uptime for local services
- Complete offline operation verification

### Automated Testing Pipeline
```bash
# Performance benchmarks
make test-performance

# Accuracy evaluation
make test-accuracy

# Integration tests
make test-integration

# Full test suite
make test-all
```

## Performance Optimizations

### Vector Store Optimization
- **ChromaDB Configuration**: Optimized for read-heavy workloads
- **Index Strategy**: HNSW algorithm for fast approximate nearest neighbor search
- **Memory Management**: Persistent storage with intelligent caching
- **Batch Operations**: Efficient bulk embedding insertion

### Embedding Optimization
- **Model Selection**: all-MiniLM-L6-v2 chosen for optimal speed-accuracy tradeoff
- **Normalization**: Unit vector normalization for consistent similarity scores
- **Caching**: Embedding cache for repeated queries
- **Batch Processing**: Vectorized operations for multiple documents

### LLM Inference Optimization
- **Model Choice**: Qwen3-4B balances capability with resource efficiency
- **Context Management**: Optimal prompt structure to minimize token usage
- **Parameter Tuning**: Temperature and top-p values optimized for factual responses
- **Connection Pooling**: Persistent connections to LM Studio API

## Security Considerations

### Data Privacy
- **Complete Offline Operation**: No external API calls after setup
- **Local Storage**: All data remains on user's hardware
- **No Telemetry**: No usage tracking or data collection
- **Transparent Processing**: Open-source components with auditable code

### System Security
- **Input Validation**: Query sanitization and length limits
- **Resource Limits**: Memory and CPU usage constraints
- **File System Access**: Restricted to designated directories
- **Network Isolation**: Optional network disconnection verification

## Deployment Architecture

### Local Development Setup
```bash
# Automated setup pipeline
make setup          # Full installation and configuration
make download       # Wiki data acquisition
make ingest         # Vector store creation
make serve          # Start web interface
```

### Production Deployment
- **Containerization**: Docker support for consistent environments
- **Resource Requirements**: 8GB RAM minimum, 16GB recommended
- **Storage Needs**: ~2GB for wiki data, ~1GB for vector store
- **Hardware Acceleration**: Optional GPU support for faster inference

### Monitoring and Maintenance
- **Health Checks**: Automated service status verification
- **Performance Monitoring**: Response time and accuracy tracking
- **Update Procedures**: Wiki refresh and model update workflows
- **Backup Strategy**: Vector store and configuration backup procedures