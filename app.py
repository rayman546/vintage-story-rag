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
from model_config import ModelConfiguration, ModelRegistry, ConfigurationLoader, ModelInfo
from model_validator import ModelValidator
from loguru import logger

# Global instances
query_engine: Optional[VintageStoryQueryEngine] = None
performance_monitor: Optional[PerformanceMonitor] = None
model_registry: Optional[ModelRegistry] = None
current_model_config: Optional[ModelConfiguration] = None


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
        
        # Initialize model registry and configuration
        global model_registry, current_model_config
        model_registry = ModelRegistry()
        
        # Load model configuration from multiple sources
        config_loader = ConfigurationLoader()
        current_model_config = config_loader.load_configuration()
        logger.info(f"✅ Model configuration loaded from: {current_model_config.config_source}")
        
        # Configuration (use model config values)
        vector_store_dir = os.getenv("VECTOR_STORE_DIR", "chroma_vs_wiki")
        lm_studio_url = current_model_config.lm_studio_url
        lm_studio_model = current_model_config.lm_studio_model
        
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
        
        # Initialize base query engine with model configuration
        base_engine = VintageStoryQueryEngine(
            vector_store_dir=vector_store_dir,
            lm_studio_base_url=lm_studio_url,
            lm_studio_model=lm_studio_model,
            embedding_model=current_model_config.embedding_model,
            reranker_model=current_model_config.reranker_model,
            embedding_device=current_model_config.embedding_device,
            reranker_device=current_model_config.reranker_device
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


# Model Configuration API Models
class ModelConfigRequest(BaseModel):
    """Request model for model configuration endpoint."""
    embedding_model: Optional[str] = Field(None, description="Embedding model name")
    embedding_device: Optional[str] = Field(None, description="Device for embedding model (auto, cpu, cuda)")
    embedding_backend: Optional[str] = Field(None, description="Backend for embedding model (pytorch, onnx, openvino)")
    reranker_model: Optional[str] = Field(None, description="Reranking model name")
    reranker_device: Optional[str] = Field(None, description="Device for reranking model (auto, cpu, cuda)")
    reranker_backend: Optional[str] = Field(None, description="Backend for reranking model (pytorch, onnx, openvino)")
    lm_studio_url: Optional[str] = Field(None, description="LM Studio API URL")
    lm_studio_model: Optional[str] = Field(None, description="LM Studio model name")
    llm_temperature: Optional[float] = Field(None, ge=0.0, le=2.0, description="LLM temperature (0.0-2.0)")
    llm_max_tokens: Optional[int] = Field(None, gt=0, description="Maximum tokens for LLM generation")
    llm_top_p: Optional[float] = Field(None, ge=0.0, le=1.0, description="LLM top-p parameter (0.0-1.0)")
    retrieval_k: Optional[int] = Field(None, gt=0, description="Number of documents to retrieve")
    rerank_k: Optional[int] = Field(None, gt=0, description="Number of documents to rerank")
    enable_performance_warnings: Optional[bool] = Field(None, description="Enable performance warnings")
    performance_target_ms: Optional[float] = Field(None, gt=0, description="Performance target in milliseconds")


class ModelInfoResponse(BaseModel):
    """Response model for model information."""
    name: str = Field(..., description="Model name")
    model_type: str = Field(..., description="Model type (embedding, reranker, generation)")
    size: str = Field(..., description="Model size category (small, medium, large)")
    speed: str = Field(..., description="Model speed category (fast, medium, slow)")
    memory_mb: int = Field(..., description="Memory usage in MB")
    dimensions: Optional[int] = Field(None, description="Embedding dimensions (for embedding models)")
    max_sequence_length: Optional[int] = Field(None, description="Maximum sequence length")
    avg_latency_ms: Optional[float] = Field(None, description="Average latency in milliseconds")
    throughput_queries_per_sec: Optional[float] = Field(None, description="Throughput in queries per second")
    description: str = Field(..., description="Model description")
    recommended_use_cases: List[str] = Field(..., description="Recommended use cases")
    performance_notes: List[str] = Field(..., description="Performance notes")
    compatibility_notes: List[str] = Field(..., description="Compatibility notes")
    supports_gpu: bool = Field(..., description="Whether model supports GPU")
    supports_cpu: bool = Field(..., description="Whether model supports CPU")


class ModelListResponse(BaseModel):
    """Response model for available models endpoint."""
    models: Dict[str, List[ModelInfoResponse]] = Field(..., description="Available models by type")
    total_count: int = Field(..., description="Total number of available models")
    model_types: List[str] = Field(..., description="Available model types")


class CurrentModelConfigResponse(BaseModel):
    """Response model for current model configuration endpoint."""
    embedding_model: str = Field(..., description="Current embedding model")
    embedding_device: Optional[str] = Field(..., description="Current embedding device")
    embedding_backend: str = Field(..., description="Current embedding backend")
    reranker_model: str = Field(..., description="Current reranking model")
    reranker_device: Optional[str] = Field(..., description="Current reranking device")
    reranker_backend: str = Field(..., description="Current reranking backend")
    lm_studio_url: str = Field(..., description="Current LM Studio URL")
    lm_studio_model: str = Field(..., description="Current LM Studio model")
    llm_temperature: float = Field(..., description="Current LLM temperature")
    llm_max_tokens: int = Field(..., description="Current LLM max tokens")
    llm_top_p: float = Field(..., description="Current LLM top-p")
    retrieval_k: int = Field(..., description="Current retrieval k")
    rerank_k: int = Field(..., description="Current rerank k")
    enable_performance_warnings: bool = Field(..., description="Performance warnings enabled")
    performance_target_ms: float = Field(..., description="Performance target in milliseconds")
    config_source: str = Field(..., description="Configuration source")
    config_file_path: Optional[str] = Field(..., description="Configuration file path if used")


class ModelConfigResponse(BaseModel):
    """Response model for model configuration endpoint."""
    success: bool = Field(..., description="Whether configuration was successful")
    message: str = Field(..., description="Success or error message")
    validation_result: Optional[Dict[str, Any]] = Field(None, description="Validation results")
    warnings: List[str] = Field(default_factory=list, description="Configuration warnings")
    recommendations: List[str] = Field(default_factory=list, description="Configuration recommendations")
    restart_required: bool = Field(False, description="Whether application restart is required")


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


# Model Configuration Endpoints

@app.post("/api/configure-models", response_model=ModelConfigResponse)
async def configure_models(request: ModelConfigRequest):
    """
    Configure model settings for runtime model switching.
    
    This endpoint allows updating model configurations including embedding models,
    reranking models, and LM Studio settings. The configuration is validated
    and applied if valid, with appropriate warnings and recommendations.
    
    Args:
        request: Model configuration request with optional model settings
        
    Returns:
        ModelConfigResponse: Configuration result with validation details
        
    Raises:
        HTTPException: If configuration fails or models are not available
    """
    global current_model_config, query_engine
    
    if not model_registry or not current_model_config:
        raise HTTPException(
            status_code=503,
            detail="Model configuration system not initialized"
        )
    
    try:
        logger.info("🔧 Processing model configuration request...")
        
        # Create updated configuration by merging current config with request
        config_dict = current_model_config.__dict__.copy()
        
        # Update only provided fields
        for field, value in request.dict(exclude_unset=True).items():
            if value is not None:
                config_dict[field] = value
        
        # Create new configuration
        new_config = ModelConfiguration(**config_dict)
        new_config.config_source = "api"
        
        # Validate the new configuration
        validator = ModelValidator(model_registry)
        validation_result = validator.validate_configuration(new_config)
        
        # Prepare response data
        response_data = {
            "success": validation_result.is_valid,
            "message": "Configuration updated successfully" if validation_result.is_valid else "Configuration validation failed",
            "validation_result": {
                "is_valid": validation_result.is_valid,
                "errors": validation_result.errors,
                "warnings": validation_result.warnings,
                "performance_warnings": validation_result.performance_warnings,
                "compatibility_issues": validation_result.compatibility_issues,
                "resource_warnings": validation_result.resource_warnings,
                "estimated_total_memory_mb": validation_result.estimated_total_memory_mb,
                "estimated_total_latency_ms": validation_result.estimated_total_latency_ms,
                "performance_impact_level": validation_result.performance_impact_level
            },
            "warnings": validation_result.warnings + validation_result.performance_warnings + validation_result.resource_warnings,
            "recommendations": validation_result.recommendations,
            "restart_required": True  # Runtime switching not yet implemented
        }
        
        if validation_result.is_valid:
            # Update current configuration
            current_model_config = new_config
            logger.info("✅ Model configuration updated successfully")
            
            # Log configuration changes
            changes = []
            for field, value in request.dict(exclude_unset=True).items():
                if value is not None:
                    changes.append(f"{field}: {value}")
            
            if changes:
                logger.info(f"Configuration changes: {', '.join(changes)}")
            
            # Note: Actual model switching would require restarting the query engine
            # This is marked as restart_required=True for now
            response_data["message"] = "Configuration updated successfully. Restart required to apply changes."
            
        else:
            logger.warning(f"Model configuration validation failed: {validation_result.errors}")
            response_data["message"] = f"Configuration validation failed: {'; '.join(validation_result.errors)}"
        
        return ModelConfigResponse(**response_data)
        
    except ValueError as e:
        logger.error(f"Invalid model configuration: {e}")
        raise HTTPException(
            status_code=400,
            detail=f"Invalid configuration: {str(e)}"
        )
    except Exception as e:
        logger.error(f"Model configuration failed: {e}")
        logger.opt(exception=True).debug("Full traceback for model configuration failure")
        raise HTTPException(
            status_code=500,
            detail=f"Configuration failed: {str(e)}"
        )


@app.get("/api/models/available", response_model=ModelListResponse)
async def list_available_models(model_type: Optional[str] = None):
    """
    List all available models with their metadata and performance characteristics.
    
    This endpoint returns comprehensive information about available models including
    performance characteristics, memory usage, speed ratings, and compatibility notes.
    Results can be filtered by model type.
    
    Args:
        model_type: Optional filter by model type ("embedding", "reranker", "generation")
        
    Returns:
        ModelListResponse: Available models with metadata
        
    Raises:
        HTTPException: If model registry is not available
    """
    if not model_registry:
        raise HTTPException(
            status_code=503,
            detail="Model registry not initialized"
        )
    
    try:
        logger.info(f"📋 Listing available models (type filter: {model_type or 'all'})")
        
        # Get models by type or all models
        if model_type:
            if model_type not in ["embedding", "reranker", "generation"]:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid model type: {model_type}. Must be one of: embedding, reranker, generation"
                )
            models_dict = {model_type: model_registry.get_models_by_type(model_type)}
        else:
            models_dict = {
                "embedding": model_registry.get_models_by_type("embedding"),
                "reranker": model_registry.get_models_by_type("reranker"),
                "generation": model_registry.get_models_by_type("generation")
            }
        
        # Convert ModelInfo objects to response format
        response_models = {}
        total_count = 0
        
        for mtype, models in models_dict.items():
            response_models[mtype] = []
            for model_name, model_info in models.items():
                model_response = ModelInfoResponse(
                    name=model_info.name,
                    model_type=model_info.model_type,
                    size=model_info.size.value,
                    speed=model_info.speed.value,
                    memory_mb=model_info.memory_mb,
                    dimensions=model_info.dimensions,
                    max_sequence_length=model_info.max_sequence_length,
                    avg_latency_ms=model_info.avg_latency_ms,
                    throughput_queries_per_sec=model_info.throughput_queries_per_sec,
                    description=model_info.description,
                    recommended_use_cases=model_info.recommended_use_cases,
                    performance_notes=model_info.performance_notes,
                    compatibility_notes=model_info.compatibility_notes,
                    supports_gpu=model_info.supports_gpu,
                    supports_cpu=model_info.supports_cpu
                )
                response_models[mtype].append(model_response)
                total_count += 1
        
        # Get available model types
        model_types = list(response_models.keys())
        
        logger.info(f"✅ Listed {total_count} models across {len(model_types)} types")
        
        return ModelListResponse(
            models=response_models,
            total_count=total_count,
            model_types=model_types
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to list available models: {e}")
        logger.opt(exception=True).debug("Full traceback for model listing failure")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to list models: {str(e)}"
        )


@app.get("/api/models/current", response_model=CurrentModelConfigResponse)
async def get_current_configuration():
    """
    Get the current model configuration settings.
    
    This endpoint returns the complete current model configuration including
    all model settings, performance parameters, and configuration metadata.
    
    Returns:
        CurrentModelConfigResponse: Current model configuration
        
    Raises:
        HTTPException: If configuration is not available
    """
    if not current_model_config:
        raise HTTPException(
            status_code=503,
            detail="Model configuration not initialized"
        )
    
    try:
        logger.info("📋 Retrieving current model configuration")
        
        response = CurrentModelConfigResponse(
            embedding_model=current_model_config.embedding_model,
            embedding_device=current_model_config.embedding_device,
            embedding_backend=current_model_config.embedding_backend.value,
            reranker_model=current_model_config.reranker_model,
            reranker_device=current_model_config.reranker_device,
            reranker_backend=current_model_config.reranker_backend.value,
            lm_studio_url=current_model_config.lm_studio_url,
            lm_studio_model=current_model_config.lm_studio_model,
            llm_temperature=current_model_config.llm_temperature,
            llm_max_tokens=current_model_config.llm_max_tokens,
            llm_top_p=current_model_config.llm_top_p,
            retrieval_k=current_model_config.retrieval_k,
            rerank_k=current_model_config.rerank_k,
            enable_performance_warnings=current_model_config.enable_performance_warnings,
            performance_target_ms=current_model_config.performance_target_ms,
            config_source=current_model_config.config_source,
            config_file_path=current_model_config.config_file_path
        )
        
        logger.info("✅ Current model configuration retrieved successfully")
        return response
        
    except Exception as e:
        logger.error(f"Failed to get current configuration: {e}")
        logger.opt(exception=True).debug("Full traceback for configuration retrieval failure")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get current configuration: {str(e)}"
        )


# Runtime Model Switching Endpoints

class ModelSwitchRequest(BaseModel):
    """Request model for model switching endpoint."""
    model_name: str = Field(..., description="Name of the new model to switch to")
    device: Optional[str] = Field(None, description="Device to load model on (auto, cpu, cuda)")
    backend: Optional[str] = Field(None, description="Backend to use (pytorch, onnx, openvino)")
    lm_studio_url: Optional[str] = Field(None, description="LM Studio URL (for generation models)")
    force: bool = Field(False, description="Force switch even with validation warnings")


class ModelSwitchResponse(BaseModel):
    """Response model for model switching endpoint."""
    success: bool = Field(..., description="Whether the switch was initiated successfully")
    operation_id: str = Field(..., description="Operation ID for tracking progress")
    message: str = Field(..., description="Success or error message")
    estimated_duration_seconds: Optional[float] = Field(None, description="Estimated duration for the switch")


class ModelSwitchStatusResponse(BaseModel):
    """Response model for model switching status endpoint."""
    operation_id: str = Field(..., description="Operation ID")
    model_type: str = Field(..., description="Type of model being switched")
    old_model_name: Optional[str] = Field(None, description="Name of the old model")
    new_model_name: str = Field(..., description="Name of the new model")
    status: str = Field(..., description="Current status of the operation")
    progress_percent: float = Field(..., description="Progress percentage (0-100)")
    current_step: str = Field(..., description="Current step description")
    duration: Optional[float] = Field(None, description="Duration so far in seconds")
    error_message: Optional[str] = Field(None, description="Error message if failed")
    warnings: List[str] = Field(default_factory=list, description="Warning messages")


class ModelMemoryStatusResponse(BaseModel):
    """Response model for model memory status endpoint."""
    current_usage_mb: float = Field(..., description="Current memory usage in MB")
    peak_usage_mb: float = Field(..., description="Peak memory usage in MB")
    available_mb: float = Field(..., description="Available memory in MB")
    model_memory_estimates: Dict[str, Optional[str]] = Field(..., description="Memory estimates by model type")


@app.post("/api/models/switch/embedding", response_model=ModelSwitchResponse)
async def switch_embedding_model(request: ModelSwitchRequest):
    """
    Switch the embedding model at runtime.
    
    This endpoint allows switching the embedding model without restarting the application.
    The operation is atomic and includes proper cleanup of the old model.
    
    Args:
        request: Model switch request with new model details
        
    Returns:
        ModelSwitchResponse: Operation details and tracking ID
        
    Raises:
        HTTPException: If switching fails or query engine not available
    """
    if not query_engine:
        raise HTTPException(
            status_code=503,
            detail="Query engine not initialized"
        )
    
    try:
        logger.info(f"🔄 Switching embedding model to: {request.model_name}")
        
        operation_id = query_engine.switch_embedding_model(
            new_model_name=request.model_name,
            device=request.device,
            backend=request.backend,
            force=request.force
        )
        
        return ModelSwitchResponse(
            success=True,
            operation_id=operation_id,
            message=f"Embedding model switch to '{request.model_name}' initiated successfully",
            estimated_duration_seconds=30.0  # Rough estimate
        )
        
    except Exception as e:
        logger.error(f"Failed to switch embedding model: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to switch embedding model: {str(e)}"
        )


@app.post("/api/models/switch/reranker", response_model=ModelSwitchResponse)
async def switch_reranker_model(request: ModelSwitchRequest):
    """
    Switch the reranker model at runtime.
    
    This endpoint allows switching the reranker model without restarting the application.
    The operation is atomic and includes proper cleanup of the old model.
    
    Args:
        request: Model switch request with new model details
        
    Returns:
        ModelSwitchResponse: Operation details and tracking ID
        
    Raises:
        HTTPException: If switching fails or query engine not available
    """
    if not query_engine:
        raise HTTPException(
            status_code=503,
            detail="Query engine not initialized"
        )
    
    try:
        logger.info(f"🔄 Switching reranker model to: {request.model_name}")
        
        operation_id = query_engine.switch_reranker_model(
            new_model_name=request.model_name,
            device=request.device,
            backend=request.backend,
            force=request.force
        )
        
        return ModelSwitchResponse(
            success=True,
            operation_id=operation_id,
            message=f"Reranker model switch to '{request.model_name}' initiated successfully",
            estimated_duration_seconds=20.0  # Rough estimate
        )
        
    except Exception as e:
        logger.error(f"Failed to switch reranker model: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to switch reranker model: {str(e)}"
        )


@app.post("/api/models/switch/generation", response_model=ModelSwitchResponse)
async def switch_generation_model(request: ModelSwitchRequest):
    """
    Switch the generation model at runtime.
    
    This endpoint allows switching the generation model (LM Studio) without restarting
    the application. The operation validates the model is available in LM Studio.
    
    Args:
        request: Model switch request with new model details
        
    Returns:
        ModelSwitchResponse: Operation details and tracking ID
        
    Raises:
        HTTPException: If switching fails or query engine not available
    """
    if not query_engine:
        raise HTTPException(
            status_code=503,
            detail="Query engine not initialized"
        )
    
    try:
        logger.info(f"🔄 Switching generation model to: {request.model_name}")
        
        operation_id = query_engine.switch_generation_model(
            new_model_name=request.model_name,
            lm_studio_url=request.lm_studio_url,
            force=request.force
        )
        
        return ModelSwitchResponse(
            success=True,
            operation_id=operation_id,
            message=f"Generation model switch to '{request.model_name}' initiated successfully",
            estimated_duration_seconds=10.0  # Rough estimate
        )
        
    except Exception as e:
        logger.error(f"Failed to switch generation model: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to switch generation model: {str(e)}"
        )


@app.get("/api/models/switch/status/{operation_id}", response_model=ModelSwitchStatusResponse)
async def get_model_switch_status(operation_id: str):
    """
    Get the status of a model switching operation.
    
    This endpoint provides real-time status updates for model switching operations
    including progress, current step, and any errors or warnings.
    
    Args:
        operation_id: ID of the switching operation
        
    Returns:
        ModelSwitchStatusResponse: Current status of the operation
        
    Raises:
        HTTPException: If operation not found or query engine not available
    """
    if not query_engine:
        raise HTTPException(
            status_code=503,
            detail="Query engine not initialized"
        )
    
    try:
        progress = query_engine.get_model_switching_status(operation_id)
        
        if not progress:
            raise HTTPException(
                status_code=404,
                detail=f"Operation '{operation_id}' not found"
            )
        
        return ModelSwitchStatusResponse(
            operation_id=progress.operation_id,
            model_type=progress.model_type.value,
            old_model_name=progress.old_model_name,
            new_model_name=progress.new_model_name,
            status=progress.status.value,
            progress_percent=progress.progress_percent,
            current_step=progress.current_step,
            duration=progress.duration,
            error_message=progress.error_message,
            warnings=progress.warnings
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get switch status: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get switch status: {str(e)}"
        )


@app.get("/api/models/switch/status", response_model=List[ModelSwitchStatusResponse])
async def get_all_model_switch_status():
    """
    Get the status of all model switching operations.
    
    This endpoint returns the status of all active and recent model switching
    operations for monitoring and debugging purposes.
    
    Returns:
        List[ModelSwitchStatusResponse]: Status of all operations
        
    Raises:
        HTTPException: If query engine not available
    """
    if not query_engine:
        raise HTTPException(
            status_code=503,
            detail="Query engine not initialized"
        )
    
    try:
        all_progress = query_engine.get_model_switching_status()
        
        if not all_progress:
            return []
        
        return [
            ModelSwitchStatusResponse(
                operation_id=progress.operation_id,
                model_type=progress.model_type.value,
                old_model_name=progress.old_model_name,
                new_model_name=progress.new_model_name,
                status=progress.status.value,
                progress_percent=progress.progress_percent,
                current_step=progress.current_step,
                duration=progress.duration,
                error_message=progress.error_message,
                warnings=progress.warnings
            )
            for progress in all_progress
        ]
        
    except Exception as e:
        logger.error(f"Failed to get all switch status: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get all switch status: {str(e)}"
        )


@app.delete("/api/models/switch/{operation_id}")
async def cancel_model_switch(operation_id: str):
    """
    Cancel an ongoing model switching operation.
    
    This endpoint attempts to cancel a model switching operation that is in progress.
    Operations can only be cancelled during certain phases (preparing, loading).
    
    Args:
        operation_id: ID of the operation to cancel
        
    Returns:
        Dict with cancellation result
        
    Raises:
        HTTPException: If operation not found or cannot be cancelled
    """
    if not query_engine:
        raise HTTPException(
            status_code=503,
            detail="Query engine not initialized"
        )
    
    try:
        success = query_engine.model_switcher.cancel_operation(operation_id)
        
        if success:
            return {
                "success": True,
                "message": f"Operation '{operation_id}' cancelled successfully"
            }
        else:
            return {
                "success": False,
                "message": f"Operation '{operation_id}' could not be cancelled (not found or already complete)"
            }
        
    except Exception as e:
        logger.error(f"Failed to cancel operation: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to cancel operation: {str(e)}"
        )


@app.get("/api/models/memory", response_model=ModelMemoryStatusResponse)
async def get_model_memory_status():
    """
    Get current model memory usage status.
    
    This endpoint provides information about current memory usage by models,
    peak usage, and available memory for monitoring and optimization.
    
    Returns:
        ModelMemoryStatusResponse: Memory usage information
        
    Raises:
        HTTPException: If query engine not available
    """
    if not query_engine:
        raise HTTPException(
            status_code=503,
            detail="Query engine not initialized"
        )
    
    try:
        memory_status = query_engine.get_model_memory_status()
        
        return ModelMemoryStatusResponse(
            current_usage_mb=memory_status["current_usage_mb"],
            peak_usage_mb=memory_status["peak_usage_mb"],
            available_mb=memory_status["available_mb"],
            model_memory_estimates=memory_status["model_memory_estimates"]
        )
        
    except Exception as e:
        logger.error(f"Failed to get memory status: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get memory status: {str(e)}"
        )


@app.post("/api/models/cleanup")
async def cleanup_completed_operations(max_age_hours: float = 1.0):
    """
    Clean up completed model switching operations.
    
    This endpoint removes completed operations older than the specified age
    to free up memory and keep the operation history manageable.
    
    Args:
        max_age_hours: Maximum age of completed operations to keep (default: 1 hour)
        
    Returns:
        Dict with cleanup result
        
    Raises:
        HTTPException: If query engine not available
    """
    if not query_engine:
        raise HTTPException(
            status_code=503,
            detail="Query engine not initialized"
        )
    
    try:
        max_age_seconds = max_age_hours * 3600
        query_engine.model_switcher.cleanup_completed_operations(max_age_seconds)
        
        return {
            "success": True,
            "message": f"Cleaned up completed operations older than {max_age_hours} hours"
        }
        
    except Exception as e:
        logger.error(f"Failed to cleanup operations: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to cleanup operations: {str(e)}"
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