#!/usr/bin/env python3
"""
Vintage Story RAG System - FastAPI Web Interface

This module provides a FastAPI-based web interface and REST API for the
Vintage Story Wiki RAG system. Features include:
- POST /api/query endpoint with JSON request/response models
- Clean HTML interface with real-time query submission
- Health check endpoint for service monitoring
- Automatic OpenAPI documentation
"""

import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Any
from contextlib import asynccontextmanager

# FastAPI imports
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Import our query engine and error handling
from query_engine import VintageStoryQueryEngine, LLMResponse
from error_handling import get_error_handler, validate_query_input, run_health_check
from performance_monitor import PerformanceMonitor, MonitoredQueryEngine
from loguru import logger

# Global instances
query_engine: Optional[VintageStoryQueryEngine] = None
performance_monitor: Optional[PerformanceMonitor] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan manager for startup and shutdown events.
    """
    global query_engine
    
    # Startup
    logger.info("🚀 Starting Vintage Story RAG API...")
    
    try:
        # Initialize error handler
        error_handler = get_error_handler()
        
        # Configuration
        vector_store_dir = os.getenv("VECTOR_STORE_DIR", "chroma_vs_wiki")
        lm_studio_url = os.getenv("LM_STUDIO_URL", "http://localhost:1234/v1")
        lm_studio_model = os.getenv("LM_STUDIO_MODEL", "qwen3-4b-instruct")
        
        # Run comprehensive health check
        logger.info("🔍 Running startup health check...")
        health_results = run_health_check(vector_store_dir, lm_studio_url, lm_studio_model)
        
        overall_status = health_results['overall_status']
        if overall_status == 'unhealthy':
            logger.error("❌ System health check failed")
            for service, status in health_results['services'].items():
                if status != 'healthy':
                    logger.error(f"  {service}: {status}")
            
            if health_results.get('recommendations'):
                logger.error("💡 Recommendations:")
                for rec in health_results['recommendations']:
                    logger.error(f"  • {rec}")
            
            raise RuntimeError("System health check failed - cannot start API")
        
        elif overall_status == 'degraded':
            logger.warning("⚠️ System health check shows degraded performance")
            logger.warning("API will start but some features may be limited")
        else:
            logger.info("✅ System health check passed")
        
        # Initialize performance monitor
        global performance_monitor
        performance_monitor = PerformanceMonitor(
            target_latency_ms=100.0,
            enable_real_time_monitoring=True
        )
        
        # Initialize base query engine
        base_engine = VintageStoryQueryEngine(
            vector_store_dir=vector_store_dir,
            lm_studio_base_url=lm_studio_url,
            lm_studio_model=lm_studio_model
        )
        
        # Wrap with monitoring
        monitored_engine = MonitoredQueryEngine(base_engine, performance_monitor)
        query_engine = monitored_engine.query_engine
        
        logger.info("✅ Query engine initialized successfully")
        
        # Test the system with a simple query
        try:
            test_response = query_engine.query("test", fast_mode=True)
            logger.info(f"✅ System test completed - found {len(test_response.results)} results")
        except Exception as e:
            logger.warning(f"⚠️ System test failed: {e}")
            logger.warning("API will start but functionality may be limited")
        
    except Exception as e:
        logger.error(f"❌ Failed to initialize query engine: {e}")
        raise RuntimeError(f"Startup failed: {e}")
    
    yield
    
    # Shutdown
    logger.info("🛑 Shutting down Vintage Story RAG API...")


# Pydantic models for request/response
class QueryRequest(BaseModel):
    """Request model for query endpoint."""
    query: str = Field(..., min_length=1, max_length=500, description="Natural language query about Vintage Story")
    fast_mode: bool = Field(default=False, description="Skip reranking for faster responses")
    include_context: bool = Field(default=False, description="Include raw context in response")


class SourceInfo(BaseModel):
    """Information about a source document."""
    title: str = Field(..., description="Title of the source article")
    url: str = Field(..., description="URL of the source article")
    relevance_score: float = Field(..., description="Relevance score (0.0 to 1.0)")


class QueryResponse(BaseModel):
    """Response model for query endpoint."""
    query: str = Field(..., description="Original user query")
    answer: str = Field(..., description="Generated answer based on wiki content")
    confidence: str = Field(..., description="Confidence level: high, medium, or low")
    sources: List[SourceInfo] = Field(..., description="Source articles used for the answer")
    response_time: float = Field(..., description="Total response time in seconds")
    model_used: str = Field(..., description="LLM model used for generation")
    context: Optional[str] = Field(None, description="Raw context used (if requested)")
    error: Optional[str] = Field(None, description="Error message if any")
    performance_metrics: Optional[Dict[str, Any]] = Field(None, description="Performance metrics for this query")


class HealthResponse(BaseModel):
    """Response model for health check endpoint."""
    status: str = Field(..., description="Service status")
    timestamp: float = Field(..., description="Current timestamp")
    version: str = Field(..., description="API version")
    services: Dict[str, str] = Field(..., description="Status of dependent services")
    collection_stats: Dict[str, Any] = Field(..., description="Vector collection statistics")


class PerformanceMetricsResponse(BaseModel):
    """Response model for performance metrics endpoint."""
    timestamp: float = Field(..., description="Current timestamp")
    period_hours: int = Field(..., description="Analysis period in hours")
    query_performance: Dict[str, Any] = Field(..., description="Query performance metrics")
    confidence_metrics: Dict[str, Any] = Field(..., description="Confidence scoring metrics")
    memory_metrics: Dict[str, Any] = Field(..., description="Memory usage metrics")
    system_health: Dict[str, Any] = Field(..., description="System health metrics")
    performance_score: float = Field(..., description="Overall performance score")
    alerts: List[Dict[str, Any]] = Field(..., description="Recent performance alerts")
    optimization_recommendations: List[str] = Field(..., description="Performance optimization recommendations")


# Create FastAPI app
app = FastAPI(
    title="Vintage Story Wiki RAG API",
    description="A 100% offline RAG system for querying the Vintage Story Wiki using natural language",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify actual origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", response_class=HTMLResponse)
async def root():
    """
    Serve the main HTML interface.
    """
    html_content = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Vintage Story Wiki RAG</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            line-height: 1.6;
            color: #333;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        
        .container {
            max-width: 1000px;
            margin: 0 auto;
            background: white;
            border-radius: 15px;
            box-shadow: 0 20px 40px rgba(0,0,0,0.1);
            overflow: hidden;
        }
        
        .header {
            background: linear-gradient(135deg, #2c3e50 0%, #34495e 100%);
            color: white;
            padding: 30px;
            text-align: center;
        }
        
        .header h1 {
            font-size: 2.5em;
            margin-bottom: 10px;
            font-weight: 300;
        }
        
        .header p {
            font-size: 1.1em;
            opacity: 0.9;
        }
        
        .main-content {
            padding: 40px;
        }
        
        .query-section {
            margin-bottom: 30px;
        }
        
        .query-form {
            display: flex;
            gap: 15px;
            margin-bottom: 20px;
        }
        
        .query-input {
            flex: 1;
            padding: 15px;
            border: 2px solid #e0e0e0;
            border-radius: 8px;
            font-size: 16px;
            transition: border-color 0.3s;
        }
        
        .query-input:focus {
            outline: none;
            border-color: #667eea;
        }
        
        .query-button {
            padding: 15px 30px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            border-radius: 8px;
            font-size: 16px;
            cursor: pointer;
            transition: transform 0.2s;
        }
        
        .query-button:hover {
            transform: translateY(-2px);
        }
        
        .query-button:disabled {
            opacity: 0.6;
            cursor: not-allowed;
            transform: none;
        }
        
        .options {
            display: flex;
            gap: 20px;
            margin-bottom: 20px;
        }
        
        .checkbox-group {
            display: flex;
            align-items: center;
            gap: 8px;
        }
        
        .checkbox-group input[type="checkbox"] {
            width: 18px;
            height: 18px;
        }
        
        .loading {
            text-align: center;
            padding: 20px;
            color: #667eea;
            font-size: 18px;
        }
        
        .response-section {
            margin-top: 30px;
        }
        
        .response-card {
            background: #f8f9fa;
            border-radius: 10px;
            padding: 25px;
            margin-bottom: 20px;
            border-left: 4px solid #667eea;
        }
        
        .response-header {
            display: flex;
            justify-content: between;
            align-items: center;
            margin-bottom: 15px;
            flex-wrap: wrap;
            gap: 10px;
        }
        
        .confidence-badge {
            padding: 5px 12px;
            border-radius: 20px;
            font-size: 12px;
            font-weight: bold;
            text-transform: uppercase;
        }
        
        .confidence-high {
            background: #d4edda;
            color: #155724;
        }
        
        .confidence-medium {
            background: #fff3cd;
            color: #856404;
        }
        
        .confidence-low {
            background: #f8d7da;
            color: #721c24;
        }
        
        .response-time {
            font-size: 14px;
            color: #666;
        }
        
        .answer {
            font-size: 16px;
            line-height: 1.7;
            margin-bottom: 20px;
            white-space: pre-wrap;
        }
        
        .sources {
            margin-top: 20px;
        }
        
        .sources h4 {
            margin-bottom: 10px;
            color: #2c3e50;
        }
        
        .source-item {
            background: white;
            padding: 12px;
            border-radius: 6px;
            margin-bottom: 8px;
            border: 1px solid #e0e0e0;
        }
        
        .source-title {
            font-weight: bold;
            color: #2c3e50;
            margin-bottom: 4px;
        }
        
        .source-url {
            font-size: 12px;
            color: #667eea;
            text-decoration: none;
        }
        
        .source-url:hover {
            text-decoration: underline;
        }
        
        .source-score {
            float: right;
            font-size: 12px;
            color: #666;
        }
        
        .error {
            background: #f8d7da;
            color: #721c24;
            padding: 15px;
            border-radius: 8px;
            margin-top: 20px;
        }
        
        .examples {
            margin-top: 30px;
            padding: 20px;
            background: #f8f9fa;
            border-radius: 10px;
        }
        
        .examples h3 {
            margin-bottom: 15px;
            color: #2c3e50;
        }
        
        .example-queries {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 10px;
        }
        
        .example-query {
            background: white;
            padding: 12px;
            border-radius: 6px;
            cursor: pointer;
            transition: background-color 0.2s;
            border: 1px solid #e0e0e0;
        }
        
        .example-query:hover {
            background: #e9ecef;
        }
        
        @media (max-width: 768px) {
            .query-form {
                flex-direction: column;
            }
            
            .options {
                flex-direction: column;
                gap: 10px;
            }
            
            .response-header {
                flex-direction: column;
                align-items: flex-start;
            }
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🏰 Vintage Story Wiki RAG</h1>
            <p>Ask questions about Vintage Story and get instant answers from the complete wiki</p>
        </div>
        
        <div class="main-content">
            <div class="query-section">
                <form class="query-form" id="queryForm">
                    <input 
                        type="text" 
                        class="query-input" 
                        id="queryInput" 
                        placeholder="Ask anything about Vintage Story... (e.g., How do I make steel?)"
                        required
                    >
                    <button type="submit" class="query-button" id="queryButton">
                        Ask Question
                    </button>
                </form>
                
                <div class="options">
                    <div class="checkbox-group">
                        <input type="checkbox" id="fastMode">
                        <label for="fastMode">Fast Mode (skip reranking)</label>
                    </div>
                    <div class="checkbox-group">
                        <input type="checkbox" id="includeContext">
                        <label for="includeContext">Include raw context</label>
                    </div>
                </div>
            </div>
            
            <div id="loading" class="loading" style="display: none;">
                🔍 Searching the Vintage Story wiki...
            </div>
            
            <div id="response" class="response-section" style="display: none;">
                <!-- Response will be inserted here -->
            </div>
            
            <div class="examples">
                <h3>💡 Example Questions</h3>
                <div class="example-queries">
                    <div class="example-query" onclick="setQuery('How do I make steel?')">
                        How do I make steel?
                    </div>
                    <div class="example-query" onclick="setQuery('What animals can I domesticate?')">
                        What animals can I domesticate?
                    </div>
                    <div class="example-query" onclick="setQuery('Where do I find copper ore?')">
                        Where do I find copper ore?
                    </div>
                    <div class="example-query" onclick="setQuery('How does the temperature system work?')">
                        How does the temperature system work?
                    </div>
                    <div class="example-query" onclick="setQuery('What crops can I grow?')">
                        What crops can I grow?
                    </div>
                    <div class="example-query" onclick="setQuery('How do I make bread?')">
                        How do I make bread?
                    </div>
                </div>
            </div>
        </div>
    </div>

    <script>
        const queryForm = document.getElementById('queryForm');
        const queryInput = document.getElementById('queryInput');
        const queryButton = document.getElementById('queryButton');
        const loading = document.getElementById('loading');
        const response = document.getElementById('response');
        const fastModeCheckbox = document.getElementById('fastMode');
        const includeContextCheckbox = document.getElementById('includeContext');

        queryForm.addEventListener('submit', async (e) => {
            e.preventDefault();
            await submitQuery();
        });

        async function submitQuery() {
            const query = queryInput.value.trim();
            if (!query) return;

            // Show loading state
            loading.style.display = 'block';
            response.style.display = 'none';
            queryButton.disabled = true;
            queryButton.textContent = 'Searching...';

            try {
                const requestBody = {
                    query: query,
                    fast_mode: fastModeCheckbox.checked,
                    include_context: includeContextCheckbox.checked
                };

                const res = await fetch('/api/query', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify(requestBody)
                });

                const data = await res.json();

                if (!res.ok) {
                    throw new Error(data.detail || 'Query failed');
                }

                displayResponse(data);

            } catch (error) {
                displayError(error.message);
            } finally {
                // Hide loading state
                loading.style.display = 'none';
                queryButton.disabled = false;
                queryButton.textContent = 'Ask Question';
            }
        }

        function displayResponse(data) {
            const confidenceClass = `confidence-${data.confidence}`;
            
            let sourcesHtml = '';
            if (data.sources && data.sources.length > 0) {
                sourcesHtml = `
                    <div class="sources">
                        <h4>📚 Sources (${data.sources.length})</h4>
                        ${data.sources.map((source, index) => `
                            <div class="source-item">
                                <div class="source-title">${source.title}</div>
                                <span class="source-score">Relevance: ${(source.relevance_score * 100).toFixed(1)}%</span>
                                ${source.url ? `<br><a href="${source.url}" class="source-url" target="_blank">${source.url}</a>` : ''}
                            </div>
                        `).join('')}
                    </div>
                `;
            }

            let contextHtml = '';
            if (data.context) {
                contextHtml = `
                    <details style="margin-top: 20px;">
                        <summary style="cursor: pointer; font-weight: bold; margin-bottom: 10px;">🔍 Raw Context Used</summary>
                        <pre style="background: #f8f9fa; padding: 15px; border-radius: 6px; overflow-x: auto; font-size: 12px; white-space: pre-wrap;">${data.context}</pre>
                    </details>
                `;
            }

            response.innerHTML = `
                <div class="response-card">
                    <div class="response-header">
                        <div>
                            <span class="confidence-badge ${confidenceClass}">${data.confidence} confidence</span>
                        </div>
                        <div class="response-time">
                            ⚡ ${(data.response_time * 1000).toFixed(0)}ms • 🤖 ${data.model_used}
                        </div>
                    </div>
                    
                    <div class="answer">${data.answer}</div>
                    
                    ${sourcesHtml}
                    ${contextHtml}
                    
                    ${data.error ? `<div class="error">⚠️ ${data.error}</div>` : ''}
                </div>
            `;
            
            response.style.display = 'block';
        }

        function displayError(message) {
            response.innerHTML = `
                <div class="error">
                    ❌ Error: ${message}
                </div>
            `;
            response.style.display = 'block';
        }

        function setQuery(query) {
            queryInput.value = query;
            queryInput.focus();
        }

        // Auto-focus on the input when page loads
        window.addEventListener('load', () => {
            queryInput.focus();
        });
    </script>
</body>
</html>
    """
    return HTMLResponse(content=html_content)


@app.post("/api/query", response_model=QueryResponse)
async def query_api(request: QueryRequest):
    """
    Process a natural language query about Vintage Story.
    
    This endpoint performs the complete RAG pipeline:
    1. Query expansion with domain-specific terms
    2. Vector similarity search (top-10 candidates)
    3. Cross-encoder reranking (top-5 results) - optional in fast mode
    4. Context assembly with source attribution
    5. LLM answer generation via LM Studio
    
    Args:
        request: Query request with user's question and options
        
    Returns:
        QueryResponse: Generated answer with sources and metadata
        
    Raises:
        HTTPException: If query processing fails
    """
    if not query_engine:
        raise HTTPException(
            status_code=503,
            detail="Query engine not initialized. Please check server logs."
        )
    
    start_time = time.time()
    
    try:
        # Validate input
        validated_query = validate_query_input(request.query)
        logger.info(f"Processing API query: '{validated_query[:100]}{'...' if len(validated_query) > 100 else ''}' (fast_mode={request.fast_mode})")
        
        # Process query through RAG pipeline with LLM generation
        llm_response: LLMResponse = query_engine.query_with_llm(
            validated_query,
            fast_mode=request.fast_mode
        )
        
        total_time = time.time() - start_time
        
        # Format sources
        sources = [
            SourceInfo(
                title=source["title"],
                url=source["url"],
                relevance_score=source["relevance_score"]
            )
            for source in llm_response.sources
        ]
        
        # Get performance metrics if available
        performance_metrics = None
        if performance_monitor:
            try:
                # Get the latest query metrics
                if performance_monitor.query_metrics:
                    latest_metrics = performance_monitor.query_metrics[-1]
                    if latest_metrics.query == validated_query:
                        performance_metrics = {
                            "target_achieved": latest_metrics.target_achieved,
                            "confidence_score": latest_metrics.confidence_score,
                            "retrieval_quality_score": latest_metrics.retrieval_quality_score,
                            "answer_quality_score": latest_metrics.answer_quality_score,
                            "memory_usage_mb": latest_metrics.memory_usage_mb,
                            "memory_delta_mb": latest_metrics.memory_delta_mb
                        }
            except Exception as e:
                logger.warning(f"Failed to get performance metrics: {e}")
        
        # Build response
        response = QueryResponse(
            query=validated_query,
            answer=llm_response.answer,
            confidence=llm_response.confidence,
            sources=sources,
            response_time=total_time,
            model_used=llm_response.model_name,
            context=llm_response.context_used if request.include_context else None,
            error=llm_response.error,
            performance_metrics=performance_metrics
        )
        
        logger.info(f"API query completed in {total_time:.3f}s with {llm_response.confidence} confidence")
        
        return response
        
    except ValueError as e:
        # Input validation error
        logger.warning(f"Invalid query input: {e}")
        raise HTTPException(
            status_code=400,
            detail=f"Invalid query: {str(e)}"
        )
    except Exception as e:
        logger.error(f"Query processing failed: {e}")
        # Log full traceback for debugging
        logger.opt(exception=True).debug("Full traceback for query processing failure")
        raise HTTPException(
            status_code=500,
            detail=f"Query processing failed: {str(e)}"
        )


@app.get("/api/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint for service monitoring.
    
    Returns comprehensive status information about the RAG system,
    including dependent services and collection statistics.
    
    Returns:
        HealthResponse: Service health status and statistics
    """
    timestamp = time.time()
    
    # Check query engine status
    if not query_engine:
        return HealthResponse(
            status="unhealthy",
            timestamp=timestamp,
            version="1.0.0",
            services={
                "query_engine": "not_initialized",
                "vector_store": "unknown",
                "lm_studio": "unknown"
            },
            collection_stats={}
        )
    
    try:
        # Use comprehensive health check from error handler
        error_handler = get_error_handler()
        health_results = error_handler.run_health_check(
            query_engine.vector_store_dir,
            query_engine.lm_studio_base_url,
            query_engine.lm_studio_model
        )
        
        # Get collection stats
        collection_stats = query_engine.get_collection_stats()
        
        # Get performance metrics
        performance_metrics = error_handler.get_performance_metrics()
        
        # Format services status
        services = {
            "query_engine": "healthy",
            "vector_store": health_results['services']['vector_store'],
            "lm_studio": health_results['services']['lm_studio'],
            "embedding_model": health_results['services']['embedding_model'],
            "reranker_model": health_results['services']['reranker_model']
        }
        
        # Enhanced collection stats with performance data
        enhanced_stats = {
            **collection_stats,
            **performance_metrics
        }
        
        return HealthResponse(
            status=health_results['overall_status'],
            timestamp=timestamp,
            version="1.0.0",
            services=services,
            collection_stats=enhanced_stats
        )
        
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        logger.opt(exception=True).debug("Full traceback for health check failure")
        
        return HealthResponse(
            status="unhealthy",
            timestamp=timestamp,
            version="1.0.0",
            services={
                "query_engine": "unhealthy",
                "vector_store": "unknown",
                "lm_studio": "unknown",
                "embedding_model": "unknown",
                "reranker_model": "unknown"
            },
            collection_stats={"error": str(e)}
        )


@app.get("/api/stats")
async def get_stats():
    """
    Get detailed statistics about the RAG system.
    
    Returns:
        Dict: Comprehensive system statistics
    """
    if not query_engine:
        raise HTTPException(
            status_code=503,
            detail="Query engine not initialized"
        )
    
    try:
        stats = query_engine.get_collection_stats()
        offline_status = query_engine.get_offline_status()
        
        return {
            "system": {
                "status": "operational",
                "timestamp": time.time(),
                "version": "1.0.0"
            },
            "collection": stats,
            "offline_operation": offline_status,
            "configuration": {
                "retrieval_k": query_engine.retrieval_k,
                "rerank_k": query_engine.rerank_k,
                "embedding_model": query_engine.embedding_model_name,
                "reranker_model": query_engine.reranker_model_name,
                "lm_studio_url": query_engine.lm_studio_base_url,
                "lm_studio_model": query_engine.lm_studio_model
            }
        }
    except Exception as e:
        logger.error(f"Failed to get stats: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to retrieve statistics: {str(e)}"
        )


@app.get("/api/offline-status")
async def get_offline_status():
    """
    Get current offline operation status.
    
    Returns:
        Dict: Offline operation status and verification results
    """
    if not query_engine:
        raise HTTPException(
            status_code=503,
            detail="Query engine not initialized"
        )
    
    try:
        offline_status = query_engine.get_offline_status()
        return {
            "timestamp": time.time(),
            "offline_status": offline_status
        }
    except Exception as e:
        logger.error(f"Failed to get offline status: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to retrieve offline status: {str(e)}"
        )


@app.post("/api/verify-offline")
async def verify_offline_operation():
    """
    Run offline operation verification on demand.
    
    Returns:
        Dict: Offline verification results
    """
    if not query_engine:
        raise HTTPException(
            status_code=503,
            detail="Query engine not initialized"
        )
    
    try:
        from offline_verification import run_offline_verification
        
        logger.info("🔒 Running on-demand offline verification...")
        
        result = run_offline_verification(
            vector_store_dir=query_engine.vector_store_dir,
            lm_studio_url=query_engine.lm_studio_base_url,
            lm_studio_model=query_engine.lm_studio_model,
            enforce_offline=False,
            strict_mode=False
        )
        
        return {
            "timestamp": time.time(),
            "offline_mode": result.offline_mode.value,
            "network_status": result.network_status.value,
            "verification_time": result.verification_time,
            "local_services": [
                {
                    "name": service.name,
                    "type": service.type,
                    "status": service.status.value,
                    "location": service.location,
                    "required": service.required,
                    "error_message": service.error_message
                }
                for service in result.local_services
            ],
            "network_dependencies": [
                {
                    "name": dep.name,
                    "type": dep.type,
                    "status": dep.status.value,
                    "location": dep.location,
                    "required": dep.required,
                    "error_message": dep.error_message
                }
                for dep in result.network_dependencies
            ],
            "recommendations": result.recommendations,
            "warnings": result.warnings,
            "errors": result.errors
        }
        
    except ImportError:
        raise HTTPException(
            status_code=501,
            detail="Offline verification module not available"
        )
    except Exception as e:
        logger.error(f"Offline verification failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Offline verification failed: {str(e)}"
        )


@app.get("/api/performance", response_model=PerformanceMetricsResponse)
async def get_performance_metrics(hours: int = 1):
    """
    Get comprehensive performance metrics for the specified time period.
    
    Args:
        hours: Number of hours to analyze (default: 1)
        
    Returns:
        PerformanceMetricsResponse: Comprehensive performance metrics
    """
    if not performance_monitor:
        raise HTTPException(
            status_code=503,
            detail="Performance monitoring not initialized"
        )
    
    try:
        summary = performance_monitor.get_performance_summary(hours=hours)
        recommendations = performance_monitor.generate_optimization_recommendations()
        
        return PerformanceMetricsResponse(
            timestamp=time.time(),
            period_hours=hours,
            query_performance=summary["query_performance"],
            confidence_metrics=summary["confidence_metrics"],
            memory_metrics=summary["memory_metrics"],
            system_health=summary["system_health"],
            performance_score=summary["performance_score"],
            alerts=summary["alerts"],
            optimization_recommendations=recommendations
        )
        
    except Exception as e:
        logger.error(f"Failed to get performance metrics: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to retrieve performance metrics: {str(e)}"
        )


@app.get("/api/performance/dashboard")
async def get_performance_dashboard():
    """
    Get performance dashboard data for real-time monitoring.
    
    Returns:
        Dict: Dashboard data with current performance status
    """
    if not performance_monitor:
        raise HTTPException(
            status_code=503,
            detail="Performance monitoring not initialized"
        )
    
    try:
        summary = performance_monitor.get_performance_summary(hours=1)
        recommendations = performance_monitor.generate_optimization_recommendations()
        
        # Calculate performance status
        performance_score = summary["performance_score"]
        if performance_score >= 0.9:
            status = "excellent"
            status_icon = "🚀"
        elif performance_score >= 0.7:
            status = "good"
            status_icon = "✅"
        elif performance_score >= 0.5:
            status = "acceptable"
            status_icon = "⚠️"
        else:
            status = "poor"
            status_icon = "🐌"
        
        return {
            "timestamp": time.time(),
            "status": status,
            "status_icon": status_icon,
            "performance_score": performance_score,
            "target_achievement_rate": summary["query_performance"]["target_achievement_rate"],
            "average_response_time_ms": summary["query_performance"]["average_response_time_ms"],
            "total_queries": summary["query_performance"]["total_queries"],
            "success_rate": summary["query_performance"]["success_rate"],
            "average_confidence": summary["confidence_metrics"]["average_confidence"],
            "current_memory_mb": summary["memory_metrics"]["current_usage_mb"],
            "memory_growth_mb": summary["memory_metrics"]["memory_growth_mb"],
            "recent_alerts": len(summary["alerts"]),
            "critical_alerts": len([a for a in summary["alerts"] if a["severity"] == "critical"]),
            "top_recommendations": recommendations[:3],
            "system_health": summary["system_health"]
        }
        
    except Exception as e:
        logger.error(f"Failed to get dashboard data: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to retrieve dashboard data: {str(e)}"
        )


@app.post("/api/performance/export")
async def export_performance_metrics(hours: int = 24):
    """
    Export performance metrics to JSON format.
    
    Args:
        hours: Number of hours of data to export (default: 24)
        
    Returns:
        Dict: Exported performance data
    """
    if not performance_monitor:
        raise HTTPException(
            status_code=503,
            detail="Performance monitoring not initialized"
        )
    
    try:
        # Generate filename with timestamp
        timestamp = int(time.time())
        filename = f"performance_metrics_{timestamp}.json"
        
        # Export metrics
        success = performance_monitor.export_metrics(filename, hours=hours)
        
        if success:
            # Read the exported data to return it
            import json
            with open(filename, 'r') as f:
                export_data = json.load(f)
            
            return {
                "success": True,
                "filename": filename,
                "export_timestamp": timestamp,
                "period_hours": hours,
                "data": export_data
            }
        else:
            raise HTTPException(
                status_code=500,
                detail="Failed to export metrics"
            )
            
    except Exception as e:
        logger.error(f"Failed to export performance metrics: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to export performance metrics: {str(e)}"
        )


@app.get("/api/performance/alerts")
async def get_performance_alerts(hours: int = 24):
    """
    Get performance alerts for the specified time period.
    
    Args:
        hours: Number of hours to analyze (default: 24)
        
    Returns:
        Dict: Performance alerts and summary
    """
    if not performance_monitor:
        raise HTTPException(
            status_code=503,
            detail="Performance monitoring not initialized"
        )
    
    try:
        summary = performance_monitor.get_performance_summary(hours=hours)
        alerts = summary["alerts"]
        
        # Categorize alerts by severity
        alert_counts = {
            "critical": len([a for a in alerts if a["severity"] == "critical"]),
            "high": len([a for a in alerts if a["severity"] == "high"]),
            "medium": len([a for a in alerts if a["severity"] == "medium"]),
            "low": len([a for a in alerts if a["severity"] == "low"])
        }
        
        # Group alerts by type
        alert_types = {}
        for alert in alerts:
            alert_type = alert["type"]
            if alert_type not in alert_types:
                alert_types[alert_type] = []
            alert_types[alert_type].append(alert)
        
        return {
            "timestamp": time.time(),
            "period_hours": hours,
            "total_alerts": len(alerts),
            "alert_counts": alert_counts,
            "alert_types": alert_types,
            "recent_alerts": alerts[-10:] if alerts else [],  # Last 10 alerts
            "recommendations": performance_monitor.generate_optimization_recommendations()
        }
        
    except Exception as e:
        logger.error(f"Failed to get performance alerts: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to retrieve performance alerts: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn
    
    # Configuration
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8080"))
    
    logger.info(f"🚀 Starting Vintage Story RAG API on {host}:{port}")
    logger.info("📖 API Documentation available at: http://localhost:8080/docs")
    logger.info("🌐 Web Interface available at: http://localhost:8080")
    
    uvicorn.run(
        "app:app",
        host=host,
        port=port,
        reload=False,  # Set to True for development
        log_level="info"
    )