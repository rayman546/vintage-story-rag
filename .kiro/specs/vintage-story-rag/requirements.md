# Requirements Document

## Introduction

The Vintage Story Wiki RAG System is a 100% offline, privacy-first application that enables players to interact with the entire Vintage Story Wiki through natural language queries. The system uses modern Retrieval-Augmented Generation (RAG) techniques to provide instant, accurate answers without requiring internet connectivity during gameplay. This addresses the core need of players who want quick access to wiki information while playing in single-player mode without disrupting their gaming experience.

## Requirements

### Requirement 1

**User Story:** As a Vintage Story player, I want to download and process the entire Vintage Story Wiki with one click, so that I can have all wiki content available offline for querying.

#### Acceptance Criteria

1. WHEN the user runs the wiki download command THEN the system SHALL automatically fetch the complete Vintage Story Wikipedia XML dump
2. WHEN the XML dump is downloaded THEN the system SHALL process and clean the wiki markup to extract plain text content
3. WHEN processing wiki content THEN the system SHALL preserve article titles, URLs, and metadata for source attribution
4. WHEN wiki processing is complete THEN the system SHALL save articles in JSONL format for efficient ingestion
5. IF an article contains less than 100 characters THEN the system SHALL filter it out as a stub article

### Requirement 2

**User Story:** As a user, I want the system to create optimized vector embeddings of wiki content, so that I can get fast and accurate search results for my queries.

#### Acceptance Criteria

1. WHEN processing wiki articles THEN the system SHALL chunk text using recursive character splitting with 400 character chunks and 50 character overlap
2. WHEN creating embeddings THEN the system SHALL use the all-MiniLM-L6-v2 model with normalized embeddings for optimal retrieval
3. WHEN storing vectors THEN the system SHALL use ChromaDB with persistent storage for reliable access
4. WHEN chunking documents THEN the system SHALL preserve metadata including article title, URL, and source information
5. WHEN the vector store is created THEN the system SHALL persist it to disk for reuse across sessions

### Requirement 3

**User Story:** As a user, I want to run a local LLM for generating responses, so that I can get natural language answers without any external API calls.

#### Acceptance Criteria

1. WHEN the system starts THEN it SHALL connect to LM Studio running on localhost:1234 with OpenAI-compatible API
2. WHEN generating answers THEN the system SHALL use the Qwen3-4B-Instruct model for optimal reasoning and efficiency
3. WHEN making LLM requests THEN the system SHALL use temperature 0.7, max_tokens 500, and top_p 0.8 for balanced responses
4. IF the LLM service is unavailable THEN the system SHALL return an appropriate error message
5. WHEN generating responses THEN the system SHALL limit answers to information contained in the provided context

### Requirement 4

**User Story:** As a user, I want to query the wiki through both CLI and web interfaces, so that I can choose the most convenient way to access information.

#### Acceptance Criteria

1. WHEN using the CLI THEN the system SHALL accept natural language queries as command line arguments
2. WHEN using the CLI with --verbose flag THEN the system SHALL display source articles and confidence scores
3. WHEN accessing the web interface THEN the system SHALL serve a clean UI on localhost:8080
4. WHEN submitting web queries THEN the system SHALL return JSON responses with answers, sources, and confidence levels
5. WHEN using either interface THEN the system SHALL provide responses in under 100ms average latency

### Requirement 5

**User Story:** As a user, I want the system to provide accurate and relevant answers, so that I can trust the information for gameplay decisions.

#### Acceptance Criteria

1. WHEN processing queries THEN the system SHALL expand queries with domain-specific Vintage Story terminology
2. WHEN retrieving documents THEN the system SHALL initially fetch 10 candidate documents for reranking
3. WHEN reranking results THEN the system SHALL use a cross-encoder model to select the top 5 most relevant documents
4. WHEN generating answers THEN the system SHALL include source attribution with article titles and URLs
5. WHEN answer quality is insufficient THEN the system SHALL indicate low confidence and suggest the information may be incomplete

### Requirement 6

**User Story:** As a user, I want the entire system to work completely offline, so that I can use it without internet connectivity during gameplay.

#### Acceptance Criteria

1. WHEN the system is fully installed THEN it SHALL operate without any external network calls
2. WHEN all components are running THEN the system SHALL function entirely on local hardware
3. WHEN querying the system THEN it SHALL not require internet access for embeddings, LLM inference, or vector search
4. WHEN the system starts THEN it SHALL verify all required local services are available
5. IF any external dependency is detected THEN the system SHALL fail gracefully with clear error messages

### Requirement 7

**User Story:** As a user, I want simple installation and setup processes, so that I can get the system running quickly without complex configuration.

#### Acceptance Criteria

1. WHEN running the setup command THEN the system SHALL automatically create a Python virtual environment
2. WHEN installing dependencies THEN the system SHALL use pinned versions for reproducible builds
3. WHEN running the full setup THEN the system SHALL complete wiki download, processing, and ingestion automatically
4. WHEN setup is complete THEN the system SHALL provide clear instructions for starting the web interface
5. WHEN using the Makefile THEN the system SHALL support individual steps (install, download, ingest, serve) and full setup

### Requirement 8

**User Story:** As a developer, I want comprehensive testing capabilities, so that I can verify the system works correctly across different types of queries.

#### Acceptance Criteria

1. WHEN running test queries THEN the system SHALL successfully answer questions about steel production, animal domestication, and ore mining
2. WHEN testing performance THEN the system SHALL achieve sub-100ms average response times
3. WHEN evaluating answer quality THEN the system SHALL provide helpful responses for at least 85% of diverse test questions
4. WHEN testing coverage THEN the system SHALL successfully answer questions across all major Vintage Story topics
5. WHEN running health checks THEN the system SHALL report service status and availability