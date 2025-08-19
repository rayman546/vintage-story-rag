#!/usr/bin/env python3
"""
Vintage Story RAG Query Processing Engine

This module orchestrates the complete RAG pipeline from query to answer generation,
including query expansion, vector retrieval, cross-encoder reranking, context
assembly with source attribution, and local LLM inference via LM Studio.
"""

import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass

# ChromaDB for vector storage
import chromadb
from chromadb.config import Settings

# Sentence transformers for embeddings and reranking
from sentence_transformers import SentenceTransformer, CrossEncoder

# OpenAI client for LM Studio integration
from openai import OpenAI

# Import our error handling system
from error_handling import (
    get_error_handler, with_error_handling, validate_query_input,
    ErrorSeverity, ServiceStatus
)
from loguru import logger

# Import our ingestion engine
from ingest import VintageStoryRAGIngester

# Import model configuration
from model_config import ModelConfiguration


@dataclass
class QueryResult:
    """Represents a single query result with metadata."""
    text: str
    title: str
    url: str
    source: str
    chunk_id: str
    similarity_score: float
    rerank_score: Optional[float] = None
    confidence: str = "medium"


@dataclass
class QueryResponse:
    """Complete response from the query engine."""
    query: str
    expanded_query: str
    results: List[QueryResult]
    retrieval_time: float
    rerank_time: float
    total_time: float
    confidence: str


@dataclass
class LLMResponse:
    """Response from LLM generation."""
    answer: str
    context_used: str
    generation_time: float
    model_name: str
    confidence: str
    sources: List[Dict[str, str]]
    error: Optional[str] = None


class VintageStoryQueryEngine:
    """
    Orchestrates the complete RAG pipeline for Vintage Story wiki queries.
    
    Features:
    - Domain-specific query expansion
    - Vector similarity search with top-10 retrieval
    - Cross-encoder reranking for top-5 selection
    - Context assembly with source attribution
    - Local LLM inference via LM Studio
    - Runtime model switching capabilities
    """
    
    def __init__(
        self,
        vector_store_dir: str = "chroma_vs_wiki",
        embedding_model_name: str = "all-MiniLM-L6-v2",
        reranker_model_name: str = "cross-encoder/ms-marco-MiniLM-L6-v2",
        retrieval_k: int = 10,
        rerank_k: int = 5,
        lm_studio_base_url: str = "http://localhost:1234/v1",
        lm_studio_model: str = "qwen3-4b-instruct",
        llm_temperature: float = 0.7,
        llm_max_tokens: int = 500,
        llm_top_p: float = 0.8,
        model_config: Optional[ModelConfiguration] = None
    ):
        """
        Initialize the query processing engine.
        
        Args:
            vector_store_dir: Directory containing ChromaDB vector store
            embedding_model_name: Name of the embedding model for retrieval
            reranker_model_name: Name of the cross-encoder model for reranking
            retrieval_k: Number of candidates to retrieve from vector search
            rerank_k: Number of results to return after reranking
            lm_studio_base_url: Base URL for LM Studio API
            lm_studio_model: Model name to use in LM Studio
            llm_temperature: Temperature for LLM generation
            llm_max_tokens: Maximum tokens for LLM response
            llm_top_p: Top-p value for LLM generation
            model_config: Optional ModelConfiguration object for advanced configuration
        """
        self.vector_store_dir = Path(vector_store_dir)
        self.embedding_model_name = embedding_model_name
        self.reranker_model_name = reranker_model_name
        self.retrieval_k = retrieval_k
        self.rerank_k = rerank_k
        
        # LM Studio configuration
        self.lm_studio_base_url = lm_studio_base_url
        self.lm_studio_model = lm_studio_model
        self.llm_temperature = llm_temperature
        self.llm_max_tokens = llm_max_tokens
        self.llm_top_p = llm_top_p
        
        # Get error handler for comprehensive error handling
        self.error_handler = get_error_handler()
        
        # Initialize model configuration
        if model_config:
            self.model_config = model_config
        else:
            # Create default configuration from parameters
            from model_config import ModelConfiguration, ModelBackend
            self.model_config = ModelConfiguration(
                embedding_model=embedding_model_name,
                reranker_model=reranker_model_name,
                lm_studio_url=lm_studio_base_url,
                lm_studio_model=lm_studio_model,
                llm_temperature=llm_temperature,
                llm_max_tokens=llm_max_tokens,
                llm_top_p=llm_top_p,
                retrieval_k=retrieval_k,
                rerank_k=rerank_k
            )
        
        # Initialize model registry and validator for runtime switching
        from model_config import ModelRegistry
        from model_validator import ModelValidator
        from model_switcher import ModelSwitcher
        
        self.model_registry = ModelRegistry()
        self.model_validator = ModelValidator(self.model_registry)
        self.model_switcher = ModelSwitcher(self.model_registry, self.model_validator)
        
        # Register callbacks for model switching events
        self.model_switcher.register_callback("after_switch", self._on_model_switched)
        self.model_switcher.register_callback("on_error", self._on_model_switch_error)
        
        # Initialize models with error handling
        self._initialize_models()
        
        # Initialize vector store with validation
        self._initialize_vector_store()
        
        # Domain-specific query expansion terms
        self.domain_expansions = self._load_domain_expansions()
        
        # Test LM Studio connection with health check
        self._test_llm_connection()
        
        # Run offline verification if requested
        self._verify_offline_operation()
    
    @with_error_handling("embedding_model_initialization", ErrorSeverity.CRITICAL)
    def _initialize_embedding_model(self):
        """Initialize embedding model with error handling."""
        logger.info(f"Loading embedding model: {self.model_config.embedding_model}")
        self.embedding_model = SentenceTransformer(
            self.model_config.embedding_model,
            device=self.model_config.embedding_device,
            backend=self.model_config.embedding_backend.value if hasattr(self.model_config.embedding_backend, 'value') else self.model_config.embedding_backend
        )
        self.embedding_model.model_name = self.model_config.embedding_model
        
        # Register with model switcher
        from model_switcher import ModelType
        self.model_switcher._current_models[ModelType.EMBEDDING] = self.embedding_model
        self.model_switcher._current_config = self.model_config
        
        self.error_handler.service_health.embedding_model = ServiceStatus.HEALTHY
        logger.info(f"✅ Embedding model loaded successfully")
    
    @with_error_handling("reranker_model_initialization", ErrorSeverity.HIGH)
    def _initialize_reranker_model(self):
        """Initialize reranker model with error handling."""
        logger.info(f"Loading reranker model: {self.model_config.reranker_model}")
        self.reranker = CrossEncoder(
            self.model_config.reranker_model,
            device=self.model_config.reranker_device,
            backend=self.model_config.reranker_backend.value if hasattr(self.model_config.reranker_backend, 'value') else self.model_config.reranker_backend
        )
        self.reranker.model_name = self.model_config.reranker_model
        
        # Register with model switcher
        from model_switcher import ModelType
        self.model_switcher._current_models[ModelType.RERANKER] = self.reranker
        
        self.error_handler.service_health.reranker_model = ServiceStatus.HEALTHY
        logger.info(f"✅ Reranker model loaded successfully")
    
    def _initialize_models(self):
        """Initialize all models with comprehensive error handling."""
        try:
            self._initialize_embedding_model()
        except Exception as e:
            logger.error(f"❌ Failed to load embedding model: {e}")
            self.error_handler.service_health.embedding_model = ServiceStatus.UNHEALTHY
            raise RuntimeError(f"Critical: Embedding model initialization failed: {e}")
        
        try:
            self._initialize_reranker_model()
        except Exception as e:
            logger.warning(f"⚠️ Failed to load reranker model: {e}")
            logger.warning("🔄 System will continue without reranking (degraded mode)")
            self.error_handler.service_health.reranker_model = ServiceStatus.DEGRADED
            self.reranker = None  # Will skip reranking
        
        # Initialize LM Studio client
        logger.info(f"Initializing LM Studio client: {self.model_config.lm_studio_url}")
        self.llm_client = OpenAI(
            base_url=self.model_config.lm_studio_url,
            api_key=self.model_config.lm_studio_api_key
        )
        
        # Register generation model with switcher
        from model_switcher import ModelType
        class GenerationModelPlaceholder:
            def __init__(self, model_name: str):
                self.model_name = model_name
                self.model_type = "generation"
        
        self.model_switcher._current_models[ModelType.GENERATION] = GenerationModelPlaceholder(self.model_config.lm_studio_model)
    
    def _initialize_vector_store(self):
        """Initialize vector store with comprehensive validation."""
        # Check vector store health
        vector_store_status = self.error_handler.check_vector_store_health(self.vector_store_dir)
        
        if vector_store_status == ServiceStatus.UNHEALTHY:
            raise FileNotFoundError(f"Vector store not found at {self.vector_store_dir}. Run ingest.py first.")
        
        try:
            self.chroma_client = chromadb.PersistentClient(
                path=str(self.vector_store_dir),
                settings=Settings(anonymized_telemetry=False)
            )
            
            # Get the collection with error handling
            self.collection = self.chroma_client.get_collection("vintage_story_wiki")
            collection_count = self.collection.count()
            
            if collection_count == 0:
                logger.warning("⚠️ Vector collection is empty")
                self.error_handler.service_health.vector_store = ServiceStatus.DEGRADED
            else:
                logger.info(f"✅ Loaded collection with {collection_count:,} embeddings")
                self.error_handler.service_health.vector_store = ServiceStatus.HEALTHY
                
        except Exception as e:
            logger.error(f"❌ Failed to load vector collection: {e}")
            self.error_handler.service_health.vector_store = ServiceStatus.UNHEALTHY
            raise RuntimeError(f"Failed to load vector collection: {e}")
    
    def _load_domain_expansions(self) -> Dict[str, List[str]]:
        """
        Load Vintage Story domain-specific term expansions.
        
        Returns:
            Dict[str, List[str]]: Mapping of terms to their expansions
        """
        return {
            # Crafting and materials
            "steel": ["steel ingot", "steel making", "blister steel", "iron", "carbon", "bloomery", "blast furnace"],
            "iron": ["iron ore", "iron ingot", "iron bloom", "hematite", "limonite", "magnetite"],
            "copper": ["copper ore", "copper ingot", "malachite", "native copper"],
            "tin": ["tin ore", "tin ingot", "cassiterite"],
            "bronze": ["bronze ingot", "bronze age", "copper", "tin", "alloy"],
            "tools": ["axe", "pickaxe", "hammer", "chisel", "saw", "knife", "scythe", "hoe"],
            "weapons": ["sword", "spear", "bow", "arrow", "shield", "armor"],
            
            # Animals and domestication
            "animals": ["domestication", "taming", "breeding", "livestock", "wild animals"],
            "domestication": ["taming", "breeding", "feed", "generations", "wild", "domestic"],
            "sheep": ["wool", "mutton", "lamb", "breeding", "domestication"],
            "cattle": ["cow", "bull", "beef", "milk", "leather", "domestication"],
            "pig": ["pork", "bacon", "domestication", "breeding"],
            "chicken": ["hen", "rooster", "eggs", "feathers", "domestication"],
            "rabbit": ["bunny", "fur", "meat", "domestication"],
            
            # Mining and ores
            "mining": ["ore", "pickaxe", "underground", "cave", "shaft", "tunnel"],
            "ore": ["mining", "smelting", "metal", "rock", "vein", "deposit"],
            "coal": ["fuel", "charcoal", "carbon", "burning", "smelting"],
            "gems": ["diamond", "emerald", "quartz", "crystal", "precious stones"],
            
            # Food and cooking
            "food": ["cooking", "nutrition", "hunger", "satiety", "meals", "ingredients"],
            "cooking": ["pot", "fire", "recipe", "ingredients", "meal", "nutrition"],
            "bread": ["flour", "grain", "wheat", "baking", "dough"],
            "meat": ["protein", "cooking", "preservation", "hunting", "livestock"],
            
            # Agriculture and farming
            "farming": ["agriculture", "crops", "seeds", "harvest", "soil", "fertilizer"],
            "crops": ["wheat", "barley", "rye", "oats", "vegetables", "farming"],
            "seeds": ["planting", "crops", "farming", "harvest", "growth"],
            
            # World generation and biomes
            "world": ["generation", "biomes", "climate", "terrain", "landscape"],
            "biomes": ["climate", "temperature", "rainfall", "vegetation", "animals"],
            "climate": ["temperature", "seasons", "weather", "rainfall", "biomes"],
            
            # Game mechanics
            "temperature": ["climate", "seasons", "clothing", "fire", "hypothermia"],
            "seasons": ["spring", "summer", "autumn", "winter", "climate", "temperature"],
            "hunger": ["satiety", "food", "nutrition", "starvation", "health"],
            "health": ["damage", "healing", "medicine", "injury", "death"]
        }
    
    def _expand_query(self, query: str) -> str:
        """
        Expand query with domain-specific Vintage Story terminology.
        
        Args:
            query: Original user query
            
        Returns:
            str: Expanded query with additional relevant terms
        """
        expanded_terms = set()
        query_lower = query.lower()
        
        # Find matching terms and add their expansions
        for term, expansions in self.domain_expansions.items():
            if term in query_lower:
                expanded_terms.update(expansions)
        
        # Also check if any expansion terms are in the query
        for term, expansions in self.domain_expansions.items():
            for expansion in expansions:
                if expansion in query_lower and term not in query_lower:
                    expanded_terms.add(term)
                    expanded_terms.update(expansions)
                    break
        
        # Remove terms already in the original query
        query_words = set(re.findall(r'\b\w+\b', query_lower))
        expanded_terms = expanded_terms - query_words
        
        # Limit expansion to avoid overly long queries
        expanded_terms = list(expanded_terms)[:5]
        
        if expanded_terms:
            expanded_query = f"{query} {' '.join(expanded_terms)}"
            logger.debug(f"Query expanded: '{query}' -> '{expanded_query}'")
            return expanded_query
        
        return query
    
    @with_error_handling("vector_similarity_search", ErrorSeverity.HIGH, fallback_value=[], raise_on_error=False)
    def _similarity_search(self, query: str, k: int = 10) -> List[Dict[str, Any]]:
        """
        Perform vector similarity search to retrieve top-k candidates.
        
        Args:
            query: Query text (potentially expanded)
            k: Number of candidates to retrieve
            
        Returns:
            List[Dict]: Retrieved documents with metadata and scores
        """
        if self.error_handler.service_health.vector_store == ServiceStatus.UNHEALTHY:
            logger.error("❌ Vector store is unhealthy, cannot perform search")
            if self.error_handler.metrics:
                self.error_handler.metrics.vector_store_failures += 1
            return []
        
        if self.error_handler.service_health.embedding_model == ServiceStatus.UNHEALTHY:
            logger.error("❌ Embedding model is unhealthy, cannot generate query embedding")
            return []
        
        # Generate query embedding with timeout
        with self.error_handler.timeout_handler(10.0, "query_embedding_generation"):
            query_embedding = self.embedding_model.encode([query])
        
        # Search the collection with timeout
        with self.error_handler.timeout_handler(5.0, "vector_search"):
            results = self.collection.query(
                query_embeddings=query_embedding.tolist(),
                n_results=k,
                include=['documents', 'metadatas', 'distances']
            )
        
        # Validate results
        if not results or not results.get('documents') or not results['documents'][0]:
            logger.warning(f"⚠️ No results found for query: '{query[:50]}...'")
            return []
        
        # Format results
        candidates = []
        for i in range(len(results['documents'][0])):
            try:
                candidates.append({
                    'text': results['documents'][0][i],
                    'metadata': results['metadatas'][0][i] or {},
                    'distance': results['distances'][0][i],
                    'similarity_score': max(0.0, 1 - results['distances'][0][i])  # Ensure non-negative
                })
            except (IndexError, TypeError) as e:
                logger.warning(f"⚠️ Skipping malformed result {i}: {e}")
                continue
        
        logger.debug(f"✅ Retrieved {len(candidates)} candidates from vector search")
        return candidates
    
    @with_error_handling("candidate_reranking", ErrorSeverity.MEDIUM, fallback_value=None, raise_on_error=False)
    def _rerank_candidates(self, query: str, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Rerank candidates using cross-encoder for improved relevance.
        
        Args:
            query: Original user query (not expanded)
            candidates: List of candidate documents from similarity search
            
        Returns:
            List[Dict]: Reranked candidates with rerank scores
        """
        if not candidates:
            return candidates
        
        # Check if reranker is available
        if self.reranker is None or self.error_handler.service_health.reranker_model == ServiceStatus.UNHEALTHY:
            logger.warning("⚠️ Reranker unavailable, falling back to similarity ranking")
            return sorted(candidates, key=lambda x: x['similarity_score'], reverse=True)
        
        # Validate input
        if len(candidates) > 50:  # Limit for performance
            logger.warning(f"⚠️ Too many candidates for reranking ({len(candidates)}), using top 50")
            candidates = candidates[:50]
        
        # Prepare query-document pairs for cross-encoder
        pairs = []
        valid_candidates = []
        
        for candidate in candidates:
            text = candidate.get('text', '').strip()
            if text and len(text) > 10:  # Skip very short texts
                pairs.append((query, text))
                valid_candidates.append(candidate)
            else:
                logger.debug(f"⚠️ Skipping candidate with insufficient text: {text[:50]}...")
        
        if not pairs:
            logger.warning("⚠️ No valid candidates for reranking")
            return candidates
        
        # Get reranking scores with timeout
        with self.error_handler.timeout_handler(15.0, "reranking_prediction"):
            rerank_scores = self.reranker.predict(pairs)
        
        # Validate scores
        if len(rerank_scores) != len(valid_candidates):
            logger.error(f"❌ Reranking score mismatch: {len(rerank_scores)} scores for {len(valid_candidates)} candidates")
            return sorted(candidates, key=lambda x: x['similarity_score'], reverse=True)
        
        # Add rerank scores to candidates
        for i, candidate in enumerate(valid_candidates):
            try:
                score = float(rerank_scores[i])
                # Clamp score to reasonable range
                candidate['rerank_score'] = max(-10.0, min(10.0, score))
            except (ValueError, TypeError) as e:
                logger.warning(f"⚠️ Invalid rerank score for candidate {i}: {e}")
                candidate['rerank_score'] = 0.0
        
        # Sort by rerank score (higher is better)
        reranked = sorted(valid_candidates, key=lambda x: x['rerank_score'], reverse=True)
        
        logger.debug(f"✅ Reranked {len(valid_candidates)} candidates")
        return reranked
    
    def _determine_confidence(self, results: List[QueryResult]) -> str:
        """
        Determine overall confidence level based on result scores.
        
        Args:
            results: List of query results
            
        Returns:
            str: Confidence level ("high", "medium", "low")
        """
        if not results:
            return "low"
        
        top_result = results[0]
        
        # Use rerank score if available, otherwise similarity score
        score = top_result.rerank_score if top_result.rerank_score is not None else top_result.similarity_score
        
        if score >= 0.8:
            return "high"
        elif score >= 0.5:
            return "medium"
        else:
            return "low"
    
    def _format_results(self, candidates: List[Dict[str, Any]], k: int = 5) -> List[QueryResult]:
        """
        Format candidate results into QueryResult objects.
        
        Args:
            candidates: Raw candidate results
            k: Number of results to return
            
        Returns:
            List[QueryResult]: Formatted query results
        """
        results = []
        
        for candidate in candidates[:k]:
            metadata = candidate['metadata']
            
            result = QueryResult(
                text=candidate['text'],
                title=metadata.get('title', 'Unknown'),
                url=metadata.get('url', ''),
                source=metadata.get('source', 'vintage_story_wiki'),
                chunk_id=metadata.get('chunk_id', ''),
                similarity_score=candidate['similarity_score'],
                rerank_score=candidate.get('rerank_score'),
                confidence=self._determine_confidence([])  # Will be set later
            )
            
            results.append(result)
        
        return results
    
    @with_error_handling("query_processing", ErrorSeverity.HIGH)
    def query(self, query: str, fast_mode: bool = False) -> QueryResponse:
        """
        Process a complete query through the RAG pipeline.
        
        Args:
            query: User's natural language query
            fast_mode: Skip reranking for faster responses
            
        Returns:
            QueryResponse: Complete response with results and timing
        """
        start_time = time.time()
        
        # Validate and sanitize input
        validated_query = validate_query_input(query)
        logger.info(f"Processing query: '{validated_query[:100]}{'...' if len(validated_query) > 100 else ''}'")
        
        # Step 1: Query expansion
        expanded_query = self._expand_query(validated_query)
        
        # Step 2: Vector similarity search (retrieve top-10)
        retrieval_start = time.time()
        candidates = self._similarity_search(expanded_query, k=self.retrieval_k)
        retrieval_time = time.time() - retrieval_start
        
        if not candidates:
            logger.warning(f"⚠️ No candidates retrieved for query: '{validated_query}'")
            # Return empty response with low confidence
            return QueryResponse(
                query=validated_query,
                expanded_query=expanded_query,
                results=[],
                retrieval_time=retrieval_time,
                rerank_time=0.0,
                total_time=time.time() - start_time,
                confidence="low"
            )
        
        logger.info(f"Retrieved {len(candidates)} candidates in {retrieval_time:.3f}s")
        
        # Step 3: Cross-encoder reranking (select top-5) - skip in fast mode
        rerank_start = time.time()
        if fast_mode or self.reranker is None:
            # Skip reranking in fast mode or if reranker unavailable
            reranked_candidates = sorted(candidates, key=lambda x: x['similarity_score'], reverse=True)
            rerank_time = 0.0
            if fast_mode:
                logger.info("⚡ Skipped reranking in fast mode")
            else:
                logger.warning("⚠️ Skipped reranking due to unavailable reranker")
        else:
            reranked_candidates = self._rerank_candidates(validated_query, candidates)
            if reranked_candidates is None:  # Reranking failed, fallback
                reranked_candidates = sorted(candidates, key=lambda x: x['similarity_score'], reverse=True)
                logger.warning("⚠️ Reranking failed, using similarity ranking")
            rerank_time = time.time() - rerank_start
            logger.info(f"Reranked candidates in {rerank_time:.3f}s")
        
        # Step 4: Format results
        results = self._format_results(reranked_candidates, k=self.rerank_k)
        
        # Step 5: Determine overall confidence
        confidence = self._determine_confidence(results)
        
        total_time = time.time() - start_time
        
        # Check performance target
        if total_time > 0.1:  # 100ms target
            logger.warning(f"⚠️ Query exceeded 100ms target: {total_time:.3f}s")
        
        response = QueryResponse(
            query=validated_query,
            expanded_query=expanded_query,
            results=results,
            retrieval_time=retrieval_time,
            rerank_time=rerank_time,
            total_time=total_time,
            confidence=confidence
        )
        
        logger.info(f"✅ Query processed in {total_time:.3f}s with {confidence} confidence")
        
        return response
    
    def _verify_offline_operation(self) -> None:
        """
        Verify offline operation capabilities on startup.
        
        This method runs offline verification to ensure the system can operate
        without external dependencies, addressing requirements 6.1-6.5.
        """
        try:
            from offline_verification import run_offline_verification, OfflineMode
            
            logger.info("🔒 Verifying offline operation capabilities...")
            
            # Run offline verification
            result = run_offline_verification(
                vector_store_dir=str(self.vector_store_dir),
                lm_studio_url=self.lm_studio_base_url,
                lm_studio_model=self.lm_studio_model,
                enforce_offline=False,  # Don't enforce, just verify
                strict_mode=False       # Allow degraded operation
            )
            
            # Update service health based on verification results
            if result.offline_mode == OfflineMode.FAILED:
                logger.error("❌ Offline verification failed - system cannot operate offline")
                for error in result.errors:
                    logger.error(f"  • {error}")
                
                # Don't fail initialization, but warn user
                logger.warning("⚠️ System will attempt to continue but offline operation is not guaranteed")
                
            elif result.offline_mode == OfflineMode.DEGRADED:
                logger.warning("⚠️ Offline operation degraded - some features may be limited")
                for warning in result.warnings:
                    logger.warning(f"  • {warning}")
                
            elif result.offline_mode in [OfflineMode.VERIFIED, OfflineMode.ENFORCED]:
                logger.info("✅ Offline operation verified - system can run completely offline")
            
            # Log recommendations
            if result.recommendations:
                logger.info("💡 Offline operation recommendations:")
                for rec in result.recommendations:
                    logger.info(f"  • {rec}")
            
            # Store offline verification result for later reference
            self._offline_verification_result = result
            
        except ImportError:
            logger.warning("⚠️ Offline verification module not available")
        except Exception as e:
            logger.warning(f"⚠️ Offline verification failed: {e}")
            logger.debug("Continuing without offline verification")
    
    def _on_model_switched(self, model_type, old_model_name: str, new_model_name: str, success: bool):
        """Callback for when a model is switched."""
        if success:
            logger.info(f"Model switch completed: {model_type.value} {old_model_name} -> {new_model_name}")
            
            # Update our model references
            from model_switcher import ModelType
            if model_type == ModelType.EMBEDDING:
                self.embedding_model = self.model_switcher._current_models[ModelType.EMBEDDING]
                self.embedding_model_name = new_model_name
            elif model_type == ModelType.RERANKER:
                self.reranker = self.model_switcher._current_models[ModelType.RERANKER]
                self.reranker_model_name = new_model_name
            elif model_type == ModelType.GENERATION:
                # Update LLM client configuration
                self.lm_studio_model = new_model_name
                self.model_config.lm_studio_model = new_model_name
        else:
            logger.error(f"Model switch failed: {model_type.value} -> {new_model_name}")
    
    def _on_model_switch_error(self, model_type, new_model_name: str, error: str):
        """Callback for when a model switch fails."""
        logger.error(f"Model switch error for {model_type.value} -> {new_model_name}: {error}")
        
        # Update service health if needed
        from model_switcher import ModelType
        if model_type == ModelType.EMBEDDING:
            self.error_handler.service_health.embedding_model = ServiceStatus.DEGRADED
        elif model_type == ModelType.RERANKER:
            self.error_handler.service_health.reranker_model = ServiceStatus.DEGRADED
    
    def switch_embedding_model(self, new_model_name: str, device: Optional[str] = None, 
                              backend: Optional[str] = None, force: bool = False) -> str:
        """
        Switch the embedding model at runtime.
        
        Args:
            new_model_name: Name of the new embedding model
            device: Device to load model on (auto, cpu, cuda)
            backend: Backend to use (pytorch, onnx, openvino)
            force: Force switch even with validation warnings
            
        Returns:
            Operation ID for tracking progress
        """
        # Update configuration
        new_config = ModelConfiguration(
            embedding_model=new_model_name,
            embedding_device=device or self.model_config.embedding_device,
            embedding_backend=backend or self.model_config.embedding_backend,
            reranker_model=self.model_config.reranker_model,
            reranker_device=self.model_config.reranker_device,
            reranker_backend=self.model_config.reranker_backend,
            lm_studio_url=self.model_config.lm_studio_url,
            lm_studio_model=self.model_config.lm_studio_model,
            lm_studio_api_key=self.model_config.lm_studio_api_key,
            llm_temperature=self.model_config.llm_temperature,
            llm_max_tokens=self.model_config.llm_max_tokens,
            llm_top_p=self.model_config.llm_top_p,
            retrieval_k=self.model_config.retrieval_k,
            rerank_k=self.model_config.rerank_k,
            enable_performance_warnings=self.model_config.enable_performance_warnings,
            performance_target_ms=self.model_config.performance_target_ms,
            memory_limit_mb=self.model_config.memory_limit_mb
        )
        
        from model_switcher import ModelType
        return self.model_switcher.switch_model(ModelType.EMBEDDING, new_model_name, new_config, force)
    
    def switch_reranker_model(self, new_model_name: str, device: Optional[str] = None, 
                             backend: Optional[str] = None, force: bool = False) -> str:
        """
        Switch the reranker model at runtime.
        
        Args:
            new_model_name: Name of the new reranker model
            device: Device to load model on (auto, cpu, cuda)
            backend: Backend to use (pytorch, onnx, openvino)
            force: Force switch even with validation warnings
            
        Returns:
            Operation ID for tracking progress
        """
        # Update configuration
        new_config = ModelConfiguration(
            embedding_model=self.model_config.embedding_model,
            embedding_device=self.model_config.embedding_device,
            embedding_backend=self.model_config.embedding_backend,
            reranker_model=new_model_name,
            reranker_device=device or self.model_config.reranker_device,
            reranker_backend=backend or self.model_config.reranker_backend,
            lm_studio_url=self.model_config.lm_studio_url,
            lm_studio_model=self.model_config.lm_studio_model,
            lm_studio_api_key=self.model_config.lm_studio_api_key,
            llm_temperature=self.model_config.llm_temperature,
            llm_max_tokens=self.model_config.llm_max_tokens,
            llm_top_p=self.model_config.llm_top_p,
            retrieval_k=self.model_config.retrieval_k,
            rerank_k=self.model_config.rerank_k,
            enable_performance_warnings=self.model_config.enable_performance_warnings,
            performance_target_ms=self.model_config.performance_target_ms,
            memory_limit_mb=self.model_config.memory_limit_mb
        )
        
        from model_switcher import ModelType
        return self.model_switcher.switch_model(ModelType.RERANKER, new_model_name, new_config, force)
    
    def switch_generation_model(self, new_model_name: str, lm_studio_url: Optional[str] = None, 
                               force: bool = False) -> str:
        """
        Switch the generation model at runtime.
        
        Args:
            new_model_name: Name of the new generation model in LM Studio
            lm_studio_url: Optional new LM Studio URL
            force: Force switch even with validation warnings
            
        Returns:
            Operation ID for tracking progress
        """
        # Update configuration
        new_config = ModelConfiguration(
            embedding_model=self.model_config.embedding_model,
            embedding_device=self.model_config.embedding_device,
            embedding_backend=self.model_config.embedding_backend,
            reranker_model=self.model_config.reranker_model,
            reranker_device=self.model_config.reranker_device,
            reranker_backend=self.model_config.reranker_backend,
            lm_studio_url=lm_studio_url or self.model_config.lm_studio_url,
            lm_studio_model=new_model_name,
            lm_studio_api_key=self.model_config.lm_studio_api_key,
            llm_temperature=self.model_config.llm_temperature,
            llm_max_tokens=self.model_config.llm_max_tokens,
            llm_top_p=self.model_config.llm_top_p,
            retrieval_k=self.model_config.retrieval_k,
            rerank_k=self.model_config.rerank_k,
            enable_performance_warnings=self.model_config.enable_performance_warnings,
            performance_target_ms=self.model_config.performance_target_ms,
            memory_limit_mb=self.model_config.memory_limit_mb
        )
        
        from model_switcher import ModelType
        operation_id = self.model_switcher.switch_model(ModelType.GENERATION, new_model_name, new_config, force)
        
        # Update LLM client if URL changed
        if lm_studio_url and lm_studio_url != self.model_config.lm_studio_url:
            self.llm_client = OpenAI(
                base_url=lm_studio_url,
                api_key=self.model_config.lm_studio_api_key
            )
        
        return operation_id
    
    def get_model_switching_status(self, operation_id: Optional[str] = None):
        """
        Get status of model switching operations.
        
        Args:
            operation_id: Specific operation ID, or None for all operations
            
        Returns:
            Switching progress information
        """
        return self.model_switcher.get_switching_status(operation_id)
    
    def get_current_models(self) -> Dict[str, Optional[str]]:
        """
        Get currently loaded model names.
        
        Returns:
            Dict mapping model types to model names
        """
        return self.model_switcher.get_current_models()
    
    def get_model_memory_status(self) -> Dict[str, Any]:
        """
        Get current model memory usage status.
        
        Returns:
            Dictionary with memory usage information
        """
        return self.model_switcher.get_memory_status()
    
    def get_offline_status(self) -> Dict[str, Any]:
        """
        Get current offline operation status.
        
        Returns:
            Dict: Offline operation status and details
        """
        if hasattr(self, '_offline_verification_result'):
            result = self._offline_verification_result
            return {
                "offline_mode": result.offline_mode.value,
                "network_status": result.network_status.value,
                "local_services_healthy": sum(
                    1 for s in result.local_services 
                    if s.status.value == "healthy"
                ),
                "total_local_services": len(result.local_services),
                "network_dependencies": len(result.network_dependencies),
                "verification_time": result.verification_time,
                "last_verified": getattr(result, 'timestamp', time.time()),
                "errors": result.errors,
                "warnings": result.warnings,
                "recommendations": result.recommendations
            }
        else:
            return {
                "offline_mode": "unknown",
                "network_status": "unknown",
                "verification_status": "not_run"
            }
    
    def get_context_for_llm(self, query_response: QueryResponse) -> str:
        """
        Assemble context from query results for LLM generation.
        
        Args:
            query_response: Response from query processing
            
        Returns:
            str: Formatted context with source attribution
        """
        if not query_response.results:
            return "No relevant information found in the Vintage Story wiki."
        
        context_parts = []
        
        for i, result in enumerate(query_response.results, 1):
            # Format each result with source attribution
            context_part = f"Source {i} - {result.title}:\n{result.text}\n"
            
            if result.rerank_score is not None:
                context_part += f"(Relevance: {result.rerank_score:.3f})\n"
            else:
                context_part += f"(Similarity: {result.similarity_score:.3f})\n"
            
            context_parts.append(context_part)
        
        # Assemble final context
        context = "Based on the Vintage Story wiki, here is the relevant information:\n\n"
        context += "\n---\n\n".join(context_parts)
        
        # Add source URLs for reference
        context += "\n\nSources:\n"
        for i, result in enumerate(query_response.results, 1):
            if result.url:
                context += f"{i}. {result.title}: {result.url}\n"
        
        return context
    
    def _test_llm_connection(self) -> bool:
        """
        Test connection to LM Studio API with comprehensive health check.
        
        Returns:
            bool: True if connection successful, False otherwise
        """
        lm_studio_status = self.error_handler.check_lm_studio_health(
            self.lm_studio_base_url,
            self.lm_studio_model,
            timeout=5.0
        )
        
        if lm_studio_status == ServiceStatus.HEALTHY:
            logger.info("✅ LM Studio connection successful")
            return True
        elif lm_studio_status == ServiceStatus.DEGRADED:
            logger.warning("⚠️ LM Studio connection degraded but functional")
            return True
        else:
            logger.error("❌ LM Studio connection failed")
            logger.error("💡 Ensure LM Studio is running on localhost:1234 with the correct model loaded")
            return False
    
    def _create_prompt_template(self, query: str, context: str) -> str:
        """
        Create optimized prompt template for factual question answering.
        
        Args:
            query: User's original query
            context: Assembled context from retrieved documents
            
        Returns:
            str: Formatted prompt for LLM
        """
        prompt = f"""You are a helpful assistant specializing in the Vintage Story game. Answer the user's question based ONLY on the provided context from the Vintage Story wiki. Be accurate, concise, and helpful.

IMPORTANT GUIDELINES:
- Only use information from the provided context
- If the context doesn't contain enough information to answer the question, say so
- Be specific and practical in your answers
- Include relevant details like crafting recipes, requirements, or steps when applicable
- If mentioning game mechanics, explain them clearly
- Keep your answer focused and under 400 words

CONTEXT FROM VINTAGE STORY WIKI:
{context}

USER QUESTION: {query}

ANSWER:"""
        
        return prompt
    
    @with_error_handling("llm_response_generation", ErrorSeverity.MEDIUM, fallback_value=None, raise_on_error=False)
    def _generate_llm_response(self, query: str, context: str, query_response: QueryResponse) -> LLMResponse:
        """
        Generate answer using local LLM via LM Studio with comprehensive error handling.
        
        Args:
            query: User's original query
            context: Assembled context from retrieved documents
            query_response: Query response with retrieval results
            
        Returns:
            LLMResponse: Generated response with metadata
        """
        start_time = time.time()
        
        # Check LM Studio health
        if self.error_handler.service_health.lm_studio == ServiceStatus.UNHEALTHY:
            generation_time = time.time() - start_time
            error_msg = "LM Studio service is unhealthy"
            logger.error(f"❌ {error_msg}")
            
            if self.error_handler.metrics:
                self.error_handler.metrics.lm_studio_failures += 1
            
            # Return fallback response with retrieved context
            fallback_answer = self._create_fallback_response(context, error_msg)
            
            return LLMResponse(
                answer=fallback_answer,
                context_used=context,
                generation_time=generation_time,
                model_name=self.lm_studio_model,
                confidence="low",
                sources=self._format_sources(query_response.results),
                error=error_msg
            )
        
        # Validate context length
        if len(context) > 8000:  # Reasonable limit for context
            logger.warning(f"⚠️ Context too long ({len(context)} chars), truncating")
            context = context[:8000] + "\n\n[Context truncated for length]"
        
        # Create prompt with validation
        prompt = self._create_prompt_template(query, context)
        
        if len(prompt) > 12000:  # Safety check for prompt length
            logger.warning(f"⚠️ Prompt too long ({len(prompt)} chars), may cause issues")
        
        # Generate response with timeout and retry logic
        max_retries = 2
        for attempt in range(max_retries + 1):
            try:
                with self.error_handler.timeout_handler(30.0, "llm_generation"):
                    response = self.llm_client.chat.completions.create(
                        model=self.lm_studio_model,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=self.llm_temperature,
                        max_tokens=self.llm_max_tokens,
                        top_p=self.llm_top_p
                    )
                
                generation_time = time.time() - start_time
                
                # Validate response
                if not response or not response.choices:
                    raise ValueError("Empty response from LLM")
                
                answer = response.choices[0].message.content
                if not answer or not answer.strip():
                    raise ValueError("Empty answer from LLM")
                
                answer = answer.strip()
                
                # Basic quality check
                if len(answer) < 10:
                    logger.warning(f"⚠️ Suspiciously short answer: '{answer}'")
                
                logger.info(f"✅ LLM response generated in {generation_time:.3f}s ({len(answer)} chars)")
                
                return LLMResponse(
                    answer=answer,
                    context_used=context,
                    generation_time=generation_time,
                    model_name=self.lm_studio_model,
                    confidence=query_response.confidence,
                    sources=self._format_sources(query_response.results)
                )
                
            except Exception as e:
                if attempt < max_retries:
                    logger.warning(f"⚠️ LLM generation attempt {attempt + 1} failed: {e}, retrying...")
                    time.sleep(1)  # Brief delay before retry
                    continue
                else:
                    # Final attempt failed
                    generation_time = time.time() - start_time
                    error_msg = f"LLM generation failed after {max_retries + 1} attempts: {str(e)}"
                    logger.error(f"❌ {error_msg}")
                    
                    if self.error_handler.metrics:
                        self.error_handler.metrics.lm_studio_failures += 1
                    
                    # Return fallback response with retrieved context
                    fallback_answer = self._create_fallback_response(context, error_msg)
                    
                    return LLMResponse(
                        answer=fallback_answer,
                        context_used=context,
                        generation_time=generation_time,
                        model_name=self.lm_studio_model,
                        confidence="low",
                        sources=self._format_sources(query_response.results),
                        error=error_msg
                    )
    
    def _create_fallback_response(self, context: str, error_msg: str) -> str:
        """Create a fallback response when LLM generation fails."""
        fallback_parts = [
            "I encountered an issue generating a natural language response, but I found relevant information from the Vintage Story wiki:",
            "",
            context[:2000] + ("..." if len(context) > 2000 else ""),
            "",
            f"Technical note: {error_msg}",
            "",
            "💡 Please ensure LM Studio is running with the correct model loaded, or try again later."
        ]
        return "\n".join(fallback_parts)
    
    def _format_sources(self, results: List[QueryResult]) -> List[Dict[str, Any]]:
        """Format query results as source information."""
        sources = []
        for result in results:
            sources.append({
                "title": result.title,
                "url": result.url,
                "relevance_score": result.rerank_score or result.similarity_score
            })
        return sources
    
    def query_with_llm(self, query: str, fast_mode: bool = False) -> LLMResponse:
        """
        Process a complete query through the RAG pipeline with LLM generation.
        
        Args:
            query: User's natural language query
            
        Returns:
            LLMResponse: Complete response with generated answer
        """
        logger.info(f"Processing query with LLM: '{query}'")
        
        # Step 1: Run the standard RAG pipeline
        query_response = self.query(query, fast_mode=fast_mode)
        
        # Step 2: Assemble context for LLM
        context = self.get_context_for_llm(query_response)
        
        # Step 3: Generate answer using LLM
        llm_response = self._generate_llm_response(query, context, query_response)
        
        logger.info(f"LLM response generated in {llm_response.generation_time:.3f}s")
        
        return llm_response
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the vector collection.
        
        Returns:
            Dict: Collection statistics
        """
        try:
            count = self.collection.count()
            metadata = self.collection.metadata or {}
            
            return {
                'total_chunks': count,
                'embedding_model': self.embedding_model_name,
                'reranker_model': self.reranker_model_name,
                'collection_metadata': metadata,
                'retrieval_k': self.retrieval_k,
                'rerank_k': self.rerank_k
            }
            
        except Exception as e:
            logger.error(f"Failed to get collection stats: {e}")
            return {}


def main():
    """Main entry point for testing the query engine."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Test Vintage Story RAG Query Engine")
    parser.add_argument("query", nargs="?", default="How do I make steel?",
                       help="Query to test")
    parser.add_argument("--vector-store-dir", default="chroma_vs_wiki",
                       help="Directory containing vector store")
    parser.add_argument("--retrieval-k", type=int, default=10,
                       help="Number of candidates to retrieve")
    parser.add_argument("--rerank-k", type=int, default=5,
                       help="Number of results after reranking")
    parser.add_argument("--verbose", action="store_true",
                       help="Show detailed results")
    parser.add_argument("--stats", action="store_true",
                       help="Show collection statistics")
    parser.add_argument("--llm", action="store_true",
                       help="Generate answer using LLM")
    parser.add_argument("--lm-studio-url", default="http://localhost:1234/v1",
                       help="LM Studio base URL")
    parser.add_argument("--model", default="qwen3-4b-instruct",
                       help="Model name for LM Studio")
    
    args = parser.parse_args()
    
    try:
        # Initialize query engine
        engine = VintageStoryQueryEngine(
            vector_store_dir=args.vector_store_dir,
            retrieval_k=args.retrieval_k,
            rerank_k=args.rerank_k,
            lm_studio_base_url=args.lm_studio_url,
            lm_studio_model=args.model
        )
        
        if args.stats:
            # Show collection statistics
            stats = engine.get_collection_stats()
            print("📊 Collection Statistics:")
            for key, value in stats.items():
                print(f"  {key}: {value}")
            print()
        
        # Process query
        print(f"🔍 Query: {args.query}")
        
        if args.llm:
            # Use LLM generation
            llm_response = engine.query_with_llm(args.query)
            
            print(f"⚡ Generation time: {llm_response.generation_time:.3f}s")
            print(f"🎯 Confidence: {llm_response.confidence}")
            print(f"🤖 Model: {llm_response.model_name}")
            
            if llm_response.error:
                print(f"⚠️ Error: {llm_response.error}")
            
            print(f"\n📝 Answer:")
            print(llm_response.answer)
            
            if args.verbose and llm_response.sources:
                print(f"\n📚 Sources:")
                for i, source in enumerate(llm_response.sources, 1):
                    print(f"{i}. {source['title']} (relevance: {source['relevance_score']:.3f})")
                    if source.get('url'):
                        print(f"   {source['url']}")
                
                print(f"\n--- Context Used ---")
                print(llm_response.context_used)
        else:
            # Standard retrieval only
            response = engine.query(args.query)
            
            print(f"⚡ Processing time: {response.total_time:.3f}s")
            print(f"🎯 Confidence: {response.confidence}")
            print(f"📈 Expanded query: {response.expanded_query}")
            print(f"📄 Found {len(response.results)} results")
            print()
            
            # Show results
            for i, result in enumerate(response.results, 1):
                print(f"--- Result {i} ---")
                print(f"Title: {result.title}")
                print(f"Similarity: {result.similarity_score:.3f}")
                if result.rerank_score is not None:
                    print(f"Rerank Score: {result.rerank_score:.3f}")
                
                if args.verbose:
                    print(f"Text: {result.text}")
                    print(f"URL: {result.url}")
                    print(f"Chunk ID: {result.chunk_id}")
                else:
                    print(f"Text: {result.text[:200]}...")
                print()
            
            # Show assembled context
            if args.verbose:
                print("--- Assembled Context for LLM ---")
                context = engine.get_context_for_llm(response)
                print(context)
        
    except Exception as e:
        print(f"❌ Error: {e}")
        exit(1)


if __name__ == "__main__":
    main()