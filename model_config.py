#!/usr/bin/env python3
"""
Model Configuration Infrastructure for Vintage Story RAG System

This module provides the core infrastructure for dynamic model configuration,
including dataclasses for model settings, metadata, validation results, and
performance profiles.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Union
from enum import Enum
import asyncio
import logging
import os
import yaml
from pathlib import Path


class ModelSize(Enum):
    """Model size categories for performance estimation."""
    SMALL = "small"
    MEDIUM = "medium"
    LARGE = "large"


class ModelSpeed(Enum):
    """Model speed categories for performance estimation."""
    FAST = "fast"
    MEDIUM = "medium"
    SLOW = "slow"


class ModelBackend(Enum):
    """Supported model backends."""
    PYTORCH = "pytorch"
    ONNX = "onnx"
    OPENVINO = "openvino"


@dataclass
class ModelConfiguration:
    """
    Core model configuration dataclass with all model settings and performance options.
    
    This class centralizes all model configuration parameters including embedding models,
    reranking models, and LM Studio settings. It supports multiple configuration sources
    with hierarchical precedence (CLI > Environment > Config File > Defaults).
    
    Addresses Requirements: 1.1, 5.1, 6.1
    """
    
    # Embedding model configuration
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_device: Optional[str] = None  # auto, cpu, cuda
    embedding_backend: ModelBackend = ModelBackend.PYTORCH
    
    # Reranking model configuration
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"
    reranker_device: Optional[str] = None  # auto, cpu, cuda
    reranker_backend: ModelBackend = ModelBackend.PYTORCH
    
    # LM Studio configuration
    lm_studio_url: str = "http://localhost:1234/v1"
    lm_studio_model: str = "qwen3-4b-instruct"
    lm_studio_api_key: str = "lm-studio"  # LM Studio doesn't require real API key
    
    # Generation parameters
    llm_temperature: float = 0.7
    llm_max_tokens: int = 500
    llm_top_p: float = 0.8
    
    # Retrieval parameters
    retrieval_k: int = 10
    rerank_k: int = 5
    
    # Performance settings
    enable_performance_warnings: bool = True
    performance_target_ms: float = 100.0
    memory_limit_mb: int = 4096
    
    # Configuration metadata
    config_source: str = "default"  # default, file, environment, cli
    config_file_path: Optional[str] = None
    
    def __post_init__(self):
        """Validate configuration after initialization."""
        # Ensure backend enums are properly set
        if isinstance(self.embedding_backend, str):
            self.embedding_backend = ModelBackend(self.embedding_backend)
        if isinstance(self.reranker_backend, str):
            self.reranker_backend = ModelBackend(self.reranker_backend)
        
        # Validate numeric parameters
        if self.llm_temperature < 0.0 or self.llm_temperature > 2.0:
            raise ValueError(f"llm_temperature must be between 0.0 and 2.0, got {self.llm_temperature}")
        
        if self.llm_max_tokens < 1:
            raise ValueError(f"llm_max_tokens must be positive, got {self.llm_max_tokens}")
        
        if self.llm_top_p < 0.0 or self.llm_top_p > 1.0:
            raise ValueError(f"llm_top_p must be between 0.0 and 1.0, got {self.llm_top_p}")
        
        if self.retrieval_k < 1:
            raise ValueError(f"retrieval_k must be positive, got {self.retrieval_k}")
        
        if self.rerank_k < 1:
            raise ValueError(f"rerank_k must be positive, got {self.rerank_k}")
        
        if self.performance_target_ms <= 0:
            raise ValueError(f"performance_target_ms must be positive, got {self.performance_target_ms}")
        
        if self.memory_limit_mb < 100:
            raise ValueError(f"memory_limit_mb must be at least 100MB, got {self.memory_limit_mb}")


@dataclass
class ModelInfo:
    """
    Model metadata dataclass to store model characteristics and performance information.
    
    This class stores comprehensive metadata about available models including size,
    speed, memory usage, dimensions, and usage recommendations. Used by the model
    registry to provide performance warnings and recommendations.
    
    Addresses Requirements: 5.1, 6.1
    """
    
    name: str
    model_type: str  # "embedding", "reranker", "generation"
    size: ModelSize
    speed: ModelSpeed
    memory_mb: int
    
    # Model-specific attributes
    dimensions: Optional[int] = None  # For embedding models
    max_sequence_length: Optional[int] = None  # For all models
    
    # Performance characteristics
    avg_latency_ms: Optional[float] = None
    throughput_queries_per_sec: Optional[float] = None
    
    # Metadata
    description: str = ""
    recommended_use_cases: List[str] = field(default_factory=list)
    performance_notes: List[str] = field(default_factory=list)
    compatibility_notes: List[str] = field(default_factory=list)
    
    # Hardware requirements
    min_memory_mb: int = 0
    recommended_memory_mb: int = 0
    supports_gpu: bool = True
    supports_cpu: bool = True
    
    # Model source information
    source_url: Optional[str] = None
    license: Optional[str] = None
    model_version: Optional[str] = None
    
    def __post_init__(self):
        """Validate model info after initialization."""
        # Ensure enums are properly set
        if isinstance(self.size, str):
            self.size = ModelSize(self.size)
        if isinstance(self.speed, str):
            self.speed = ModelSpeed(self.speed)
        
        # Validate numeric parameters
        if self.memory_mb < 0:
            raise ValueError(f"memory_mb must be non-negative, got {self.memory_mb}")
        
        if self.dimensions is not None and self.dimensions < 1:
            raise ValueError(f"dimensions must be positive, got {self.dimensions}")
        
        if self.max_sequence_length is not None and self.max_sequence_length < 1:
            raise ValueError(f"max_sequence_length must be positive, got {self.max_sequence_length}")
        
        if self.avg_latency_ms is not None and self.avg_latency_ms < 0:
            raise ValueError(f"avg_latency_ms must be non-negative, got {self.avg_latency_ms}")
        
        if self.throughput_queries_per_sec is not None and self.throughput_queries_per_sec < 0:
            raise ValueError(f"throughput_queries_per_sec must be non-negative, got {self.throughput_queries_per_sec}")


@dataclass
class ValidationResult:
    """
    Configuration validation result dataclass.
    
    This class stores the results of model configuration validation including
    errors, warnings, performance warnings, and recommendations. Used to provide
    comprehensive feedback to users about their configuration choices.
    
    Addresses Requirements: 6.1
    """
    
    is_valid: bool = True
    
    # Error and warning lists
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    performance_warnings: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)
    
    # Validation details
    validated_models: Dict[str, bool] = field(default_factory=dict)  # model_name -> is_available
    compatibility_issues: List[str] = field(default_factory=list)
    resource_warnings: List[str] = field(default_factory=list)
    
    # Performance impact assessment
    estimated_total_memory_mb: Optional[int] = None
    estimated_total_latency_ms: Optional[float] = None
    performance_impact_level: str = "unknown"  # "low", "medium", "high", "unknown"
    
    def add_error(self, message: str):
        """Add an error message and mark validation as invalid."""
        self.errors.append(message)
        self.is_valid = False
    
    def add_warning(self, message: str):
        """Add a general warning message."""
        self.warnings.append(message)
    
    def add_performance_warning(self, message: str):
        """Add a performance-specific warning message."""
        self.performance_warnings.append(message)
    
    def add_recommendation(self, message: str):
        """Add a recommendation message."""
        self.recommendations.append(message)
    
    def add_compatibility_issue(self, message: str):
        """Add a compatibility issue."""
        self.compatibility_issues.append(message)
    
    def add_resource_warning(self, message: str):
        """Add a resource usage warning."""
        self.resource_warnings.append(message)
    
    def has_any_issues(self) -> bool:
        """Check if there are any errors, warnings, or issues."""
        return (
            not self.is_valid or
            len(self.warnings) > 0 or
            len(self.performance_warnings) > 0 or
            len(self.compatibility_issues) > 0 or
            len(self.resource_warnings) > 0
        )
    
    def get_summary(self) -> str:
        """Get a human-readable summary of validation results."""
        if not self.has_any_issues():
            return "✅ Configuration is valid with no issues detected."
        
        summary_parts = []
        
        if not self.is_valid:
            summary_parts.append(f"❌ {len(self.errors)} error(s)")
        
        if self.warnings:
            summary_parts.append(f"⚠️ {len(self.warnings)} warning(s)")
        
        if self.performance_warnings:
            summary_parts.append(f"🐌 {len(self.performance_warnings)} performance warning(s)")
        
        if self.compatibility_issues:
            summary_parts.append(f"🔧 {len(self.compatibility_issues)} compatibility issue(s)")
        
        if self.resource_warnings:
            summary_parts.append(f"💾 {len(self.resource_warnings)} resource warning(s)")
        
        return "Configuration validation: " + ", ".join(summary_parts)


@dataclass
class PerformanceProfile:
    """
    Performance estimation dataclass for model configurations.
    
    This class provides detailed performance estimates for model configurations
    including latency, memory usage, quality scores, and overall recommendations.
    Used to help users make informed decisions about model tradeoffs.
    
    Addresses Requirements: 5.1, 6.1
    """
    
    # Performance estimates
    estimated_latency_ms: float
    estimated_memory_mb: int
    estimated_throughput_qps: Optional[float] = None
    
    # Quality and compatibility scores (0.0 to 1.0)
    quality_score: float = 0.5
    compatibility_score: float = 1.0
    efficiency_score: float = 0.5  # Performance per resource unit
    overall_score: float = 0.5
    
    # Performance breakdown by component
    embedding_latency_ms: Optional[float] = None
    reranking_latency_ms: Optional[float] = None
    generation_latency_ms: Optional[float] = None
    
    embedding_memory_mb: Optional[int] = None
    reranking_memory_mb: Optional[int] = None
    generation_memory_mb: Optional[int] = None
    
    # Performance characteristics
    meets_target_latency: bool = False
    within_memory_limit: bool = True
    performance_tier: str = "unknown"  # "optimal", "good", "acceptable", "poor"
    
    # Recommendations
    bottleneck_component: Optional[str] = None  # "embedding", "reranking", "generation"
    optimization_suggestions: List[str] = field(default_factory=list)
    alternative_configs: List[str] = field(default_factory=list)
    
    def __post_init__(self):
        """Calculate derived metrics after initialization."""
        # Validate scores are in valid range
        for score_name, score_value in [
            ("quality_score", self.quality_score),
            ("compatibility_score", self.compatibility_score),
            ("efficiency_score", self.efficiency_score),
            ("overall_score", self.overall_score)
        ]:
            if not (0.0 <= score_value <= 1.0):
                raise ValueError(f"{score_name} must be between 0.0 and 1.0, got {score_value}")
        
        # Validate performance metrics
        if self.estimated_latency_ms < 0:
            raise ValueError(f"estimated_latency_ms must be non-negative, got {self.estimated_latency_ms}")
        
        if self.estimated_memory_mb < 0:
            raise ValueError(f"estimated_memory_mb must be non-negative, got {self.estimated_memory_mb}")
        
        if self.estimated_throughput_qps is not None and self.estimated_throughput_qps < 0:
            raise ValueError(f"estimated_throughput_qps must be non-negative, got {self.estimated_throughput_qps}")
        
        # Calculate performance tier based on latency and efficiency
        if self.meets_target_latency and self.efficiency_score >= 0.8:
            self.performance_tier = "optimal"
        elif self.meets_target_latency and self.efficiency_score >= 0.6:
            self.performance_tier = "good"
        elif self.estimated_latency_ms <= 200 and self.efficiency_score >= 0.4:
            self.performance_tier = "acceptable"
        else:
            self.performance_tier = "poor"
    
    def add_optimization_suggestion(self, suggestion: str):
        """Add an optimization suggestion."""
        self.optimization_suggestions.append(suggestion)
    
    def add_alternative_config(self, config_description: str):
        """Add an alternative configuration suggestion."""
        self.alternative_configs.append(config_description)
    
    def get_performance_summary(self) -> str:
        """Get a human-readable performance summary."""
        latency_status = "✅" if self.meets_target_latency else "⚠️"
        memory_status = "✅" if self.within_memory_limit else "❌"
        
        summary = (
            f"Performance Profile ({self.performance_tier}):\n"
            f"{latency_status} Latency: {self.estimated_latency_ms:.1f}ms\n"
            f"{memory_status} Memory: {self.estimated_memory_mb}MB\n"
            f"📊 Quality: {self.quality_score:.2f}, Efficiency: {self.efficiency_score:.2f}\n"
            f"🎯 Overall Score: {self.overall_score:.2f}"
        )
        
        if self.bottleneck_component:
            summary += f"\n🔍 Bottleneck: {self.bottleneck_component}"
        
        return summary


class ModelRegistry:
    """
    Model registry system with predefined model metadata for common embedding and reranking models.
    
    This class maintains a comprehensive registry of available models with their performance
    characteristics, memory usage, speed ratings, and quality scores. It provides methods
    to query models by type, size, and performance characteristics.
    
    Addresses Requirements: 7.1, 7.2, 7.3
    """
    
    def __init__(self):
        """Initialize the model registry with predefined model metadata."""
        self._models: Dict[str, Dict[str, ModelInfo]] = {
            "embedding": {},
            "reranker": {},
            "generation": {}
        }
        
        self._initialize_embedding_models()
        self._initialize_reranking_models()
        self._initialize_generation_models()
    
    def _initialize_embedding_models(self):
        """Initialize embedding model metadata based on sentence-transformers documentation."""
        
        # all-MiniLM-L6-v2 - Fast, small model with good performance
        self._models["embedding"]["all-MiniLM-L6-v2"] = ModelInfo(
            name="all-MiniLM-L6-v2",
            model_type="embedding",
            size=ModelSize.SMALL,
            speed=ModelSpeed.FAST,
            memory_mb=90,
            dimensions=384,
            max_sequence_length=256,
            avg_latency_ms=15.0,
            throughput_queries_per_sec=14200,
            description="Fast and efficient sentence embedding model based on MiniLM architecture",
            recommended_use_cases=[
                "Real-time applications requiring fast embeddings",
                "Resource-constrained environments",
                "General-purpose semantic similarity"
            ],
            performance_notes=[
                "Excellent speed-to-quality ratio",
                "Low memory footprint",
                "Good for most general use cases"
            ],
            compatibility_notes=[
                "Compatible with all backends (PyTorch, ONNX, OpenVINO)",
                "Works well on both CPU and GPU"
            ],
            min_memory_mb=90,
            recommended_memory_mb=150,
            supports_gpu=True,
            supports_cpu=True,
            source_url="https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2",
            license="apache-2.0"
        )
        
        # all-mpnet-base-v2 - Higher quality, medium size
        self._models["embedding"]["all-mpnet-base-v2"] = ModelInfo(
            name="all-mpnet-base-v2",
            model_type="embedding",
            size=ModelSize.MEDIUM,
            speed=ModelSpeed.MEDIUM,
            memory_mb=420,
            dimensions=768,
            max_sequence_length=384,
            avg_latency_ms=35.0,
            throughput_queries_per_sec=4000,
            description="High-quality sentence embedding model based on MPNet architecture",
            recommended_use_cases=[
                "Applications requiring high embedding quality",
                "Semantic search with complex queries",
                "Research and benchmarking"
            ],
            performance_notes=[
                "Higher quality embeddings than MiniLM models",
                "Moderate memory and compute requirements",
                "Good balance of quality and performance"
            ],
            compatibility_notes=[
                "Compatible with all backends (PyTorch, ONNX, OpenVINO)",
                "Benefits from GPU acceleration",
                "May require more memory on CPU-only systems"
            ],
            min_memory_mb=420,
            recommended_memory_mb=600,
            supports_gpu=True,
            supports_cpu=True,
            source_url="https://huggingface.co/sentence-transformers/all-mpnet-base-v2",
            license="apache-2.0"
        )
        
        # all-distilroberta-v1 - RoBERTa-based model
        self._models["embedding"]["all-distilroberta-v1"] = ModelInfo(
            name="all-distilroberta-v1",
            model_type="embedding",
            size=ModelSize.MEDIUM,
            speed=ModelSpeed.MEDIUM,
            memory_mb=290,
            dimensions=768,
            max_sequence_length=512,
            avg_latency_ms=45.0,
            throughput_queries_per_sec=3500,
            description="Sentence embedding model based on DistilRoBERTa architecture",
            recommended_use_cases=[
                "Applications requiring RoBERTa-style embeddings",
                "Longer text sequences (up to 512 tokens)",
                "Domain-specific applications where RoBERTa performs well"
            ],
            performance_notes=[
                "Good quality embeddings with RoBERTa base",
                "Handles longer sequences than MiniLM models",
                "Moderate memory requirements"
            ],
            compatibility_notes=[
                "Compatible with all backends (PyTorch, ONNX, OpenVINO)",
                "Good performance on both CPU and GPU",
                "Longer sequence support may impact performance"
            ],
            min_memory_mb=290,
            recommended_memory_mb=450,
            supports_gpu=True,
            supports_cpu=True,
            source_url="https://huggingface.co/sentence-transformers/all-distilroberta-v1",
            license="apache-2.0"
        )
    
    def _initialize_reranking_models(self):
        """Initialize reranking model metadata based on cross-encoder documentation."""
        
        # cross-encoder/ms-marco-MiniLM-L6-v2 - Fast reranker
        self._models["reranker"]["cross-encoder/ms-marco-MiniLM-L6-v2"] = ModelInfo(
            name="cross-encoder/ms-marco-MiniLM-L6-v2",
            model_type="reranker",
            size=ModelSize.SMALL,
            speed=ModelSpeed.FAST,
            memory_mb=90,
            max_sequence_length=512,
            avg_latency_ms=8.0,
            throughput_queries_per_sec=2000,
            description="Fast cross-encoder reranking model trained on MS MARCO dataset",
            recommended_use_cases=[
                "Real-time reranking applications",
                "Resource-constrained environments",
                "General-purpose passage reranking"
            ],
            performance_notes=[
                "Excellent speed for reranking tasks",
                "Low memory footprint",
                "Good baseline performance on most datasets"
            ],
            compatibility_notes=[
                "Compatible with all backends (PyTorch, ONNX, OpenVINO)",
                "Efficient on both CPU and GPU",
                "Optimized for query-passage pairs"
            ],
            min_memory_mb=90,
            recommended_memory_mb=150,
            supports_gpu=True,
            supports_cpu=True,
            source_url="https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2",
            license="apache-2.0"
        )
        
        # cross-encoder/ms-marco-MiniLM-L12-v2 - Higher quality reranker
        self._models["reranker"]["cross-encoder/ms-marco-MiniLM-L12-v2"] = ModelInfo(
            name="cross-encoder/ms-marco-MiniLM-L12-v2",
            model_type="reranker",
            size=ModelSize.MEDIUM,
            speed=ModelSpeed.MEDIUM,
            memory_mb=130,
            max_sequence_length=512,
            avg_latency_ms=15.0,
            throughput_queries_per_sec=1200,
            description="Higher-quality cross-encoder reranking model with 12 layers",
            recommended_use_cases=[
                "Applications requiring high reranking quality",
                "Complex query-passage matching",
                "Research and benchmarking"
            ],
            performance_notes=[
                "Better reranking quality than L6 model",
                "Moderate increase in memory and compute",
                "Good balance of quality and performance"
            ],
            compatibility_notes=[
                "Compatible with all backends (PyTorch, ONNX, OpenVINO)",
                "Benefits from GPU acceleration",
                "May be slower on CPU-only systems"
            ],
            min_memory_mb=130,
            recommended_memory_mb=200,
            supports_gpu=True,
            supports_cpu=True,
            source_url="https://huggingface.co/cross-encoder/ms-marco-MiniLM-L12-v2",
            license="apache-2.0"
        )
    
    def _initialize_generation_models(self):
        """Initialize generation model metadata for LM Studio models."""
        
        # qwen3-4b-instruct - Default LM Studio model
        self._models["generation"]["qwen3-4b-instruct"] = ModelInfo(
            name="qwen3-4b-instruct",
            model_type="generation",
            size=ModelSize.MEDIUM,
            speed=ModelSpeed.MEDIUM,
            memory_mb=2500,
            max_sequence_length=8192,
            avg_latency_ms=800.0,
            throughput_queries_per_sec=1.5,
            description="Qwen3 4B parameter instruction-tuned language model",
            recommended_use_cases=[
                "General question answering",
                "Text generation and completion",
                "Instruction following tasks"
            ],
            performance_notes=[
                "Good balance of quality and resource usage",
                "Optimized for instruction following",
                "Reasonable inference speed for 4B parameters"
            ],
            compatibility_notes=[
                "Requires LM Studio or compatible OpenAI API server",
                "GPU acceleration recommended for best performance",
                "Can run on CPU with reduced performance"
            ],
            min_memory_mb=2500,
            recommended_memory_mb=4000,
            supports_gpu=True,
            supports_cpu=True,
            source_url="https://huggingface.co/Qwen/Qwen2.5-4B-Instruct",
            license="apache-2.0"
        )
    
    def get_model(self, model_type: str, model_name: str) -> Optional[ModelInfo]:
        """
        Get model information by type and name.
        
        Args:
            model_type: Type of model ("embedding", "reranker", "generation")
            model_name: Name of the model
            
        Returns:
            ModelInfo object if found, None otherwise
        """
        return self._models.get(model_type, {}).get(model_name)
    
    def get_models_by_type(self, model_type: str) -> Dict[str, ModelInfo]:
        """
        Get all models of a specific type.
        
        Args:
            model_type: Type of model ("embedding", "reranker", "generation")
            
        Returns:
            Dictionary mapping model names to ModelInfo objects
        """
        return self._models.get(model_type, {}).copy()
    
    def get_models_by_size(self, size: ModelSize, model_type: Optional[str] = None) -> Dict[str, ModelInfo]:
        """
        Get models filtered by size category.
        
        Args:
            size: Model size category to filter by
            model_type: Optional model type filter
            
        Returns:
            Dictionary mapping model names to ModelInfo objects
        """
        result = {}
        
        model_types = [model_type] if model_type else self._models.keys()
        
        for mtype in model_types:
            for name, info in self._models.get(mtype, {}).items():
                if info.size == size:
                    result[name] = info
        
        return result
    
    def get_models_by_speed(self, speed: ModelSpeed, model_type: Optional[str] = None) -> Dict[str, ModelInfo]:
        """
        Get models filtered by speed category.
        
        Args:
            speed: Model speed category to filter by
            model_type: Optional model type filter
            
        Returns:
            Dictionary mapping model names to ModelInfo objects
        """
        result = {}
        
        model_types = [model_type] if model_type else self._models.keys()
        
        for mtype in model_types:
            for name, info in self._models.get(mtype, {}).items():
                if info.speed == speed:
                    result[name] = info
        
        return result
    
    def get_models_by_memory_limit(self, max_memory_mb: int, model_type: Optional[str] = None) -> Dict[str, ModelInfo]:
        """
        Get models that fit within a memory limit.
        
        Args:
            max_memory_mb: Maximum memory usage in MB
            model_type: Optional model type filter
            
        Returns:
            Dictionary mapping model names to ModelInfo objects
        """
        result = {}
        
        model_types = [model_type] if model_type else self._models.keys()
        
        for mtype in model_types:
            for name, info in self._models.get(mtype, {}).items():
                if info.memory_mb <= max_memory_mb:
                    result[name] = info
        
        return result
    
    def get_fastest_models(self, model_type: str, limit: int = 3) -> List[ModelInfo]:
        """
        Get the fastest models of a specific type.
        
        Args:
            model_type: Type of model ("embedding", "reranker", "generation")
            limit: Maximum number of models to return
            
        Returns:
            List of ModelInfo objects sorted by speed (fastest first)
        """
        models = list(self._models.get(model_type, {}).values())
        
        # Sort by throughput (higher is better) or latency (lower is better)
        models.sort(key=lambda m: (
            m.throughput_queries_per_sec or 0,
            -(m.avg_latency_ms or float('inf'))
        ), reverse=True)
        
        return models[:limit]
    
    def get_smallest_models(self, model_type: str, limit: int = 3) -> List[ModelInfo]:
        """
        Get the smallest models of a specific type by memory usage.
        
        Args:
            model_type: Type of model ("embedding", "reranker", "generation")
            limit: Maximum number of models to return
            
        Returns:
            List of ModelInfo objects sorted by memory usage (smallest first)
        """
        models = list(self._models.get(model_type, {}).values())
        models.sort(key=lambda m: m.memory_mb)
        return models[:limit]
    
    def get_recommended_models(self, model_type: str, use_case: str = "general") -> List[ModelInfo]:
        """
        Get recommended models for a specific use case.
        
        Args:
            model_type: Type of model ("embedding", "reranker", "generation")
            use_case: Use case category ("general", "speed", "quality", "memory")
            
        Returns:
            List of recommended ModelInfo objects
        """
        models = list(self._models.get(model_type, {}).values())
        
        if use_case == "speed":
            # Prioritize fast models
            models.sort(key=lambda m: (
                m.speed == ModelSpeed.FAST,
                m.throughput_queries_per_sec or 0,
                -(m.avg_latency_ms or float('inf'))
            ), reverse=True)
        elif use_case == "quality":
            # Prioritize larger, higher-quality models
            models.sort(key=lambda m: (
                m.size == ModelSize.LARGE,
                m.size == ModelSize.MEDIUM,
                m.dimensions or 0
            ), reverse=True)
        elif use_case == "memory":
            # Prioritize low-memory models
            models.sort(key=lambda m: m.memory_mb)
        else:  # general
            # Balance of speed, quality, and memory
            models.sort(key=lambda m: (
                m.size == ModelSize.SMALL,  # Prefer small models for general use
                m.speed == ModelSpeed.FAST,
                -(m.memory_mb)
            ), reverse=True)
        
        return models[:3]  # Return top 3 recommendations
    
    def get_all_models(self) -> Dict[str, Dict[str, ModelInfo]]:
        """
        Get all models in the registry.
        
        Returns:
            Complete model registry dictionary
        """
        return {
            model_type: models.copy()
            for model_type, models in self._models.items()
        }
    
    def get_model_types(self) -> List[str]:
        """
        Get all available model types.
        
        Returns:
            List of model type strings
        """
        return list(self._models.keys())
    
    def get_model_names(self, model_type: Optional[str] = None) -> List[str]:
        """
        Get all model names, optionally filtered by type.
        
        Args:
            model_type: Optional model type filter
            
        Returns:
            List of model name strings
        """
        if model_type:
            return list(self._models.get(model_type, {}).keys())
        
        names = []
        for models in self._models.values():
            names.extend(models.keys())
        return names
    
    def is_model_available(self, model_type: str, model_name: str) -> bool:
        """
        Check if a model is available in the registry.
        
        Args:
            model_type: Type of model ("embedding", "reranker", "generation")
            model_name: Name of the model
            
        Returns:
            True if model is available, False otherwise
        """
        return model_name in self._models.get(model_type, {})
    
    def get_performance_characteristics(self, model_type: str, model_name: str) -> Optional[Dict[str, Any]]:
        """
        Get performance characteristics for a specific model.
        
        Args:
            model_type: Type of model ("embedding", "reranker", "generation")
            model_name: Name of the model
            
        Returns:
            Dictionary with performance characteristics or None if model not found
        """
        model = self.get_model(model_type, model_name)
        if not model:
            return None
        
        return {
            "memory_mb": model.memory_mb,
            "avg_latency_ms": model.avg_latency_ms,
            "throughput_qps": model.throughput_queries_per_sec,
            "size": model.size.value,
            "speed": model.speed.value,
            "dimensions": model.dimensions,
            "max_sequence_length": model.max_sequence_length
        }
    
    async def integrate_lm_studio_models(self, lm_studio_url: str = "http://localhost:1234/v1") -> Dict[str, Any]:
        """
        Integrate LM Studio models with the registry to provide real-time model availability.
        
        This method detects models available in LM Studio and adds them to the generation
        models registry with inferred metadata. It provides real-time availability information
        and updates the registry with dynamic model information.
        
        Args:
            lm_studio_url: LM Studio API base URL
            
        Returns:
            Dictionary with integration results and statistics
        
        Addresses Requirements: 2.2, 6.1, 6.2, 7.1
        """
        logger = logging.getLogger(__name__)
        
        try:
            # Import here to avoid circular imports
            from lm_studio_detector import LMStudioModelDetector
            
            async with LMStudioModelDetector(lm_studio_url) as detector:
                # Test connection first
                is_connected = await detector.test_connection()
                
                if not is_connected:
                    return {
                        "success": False,
                        "error": detector.connection.connection_error,
                        "models_added": 0,
                        "models_updated": 0
                    }
                
                # Get available models
                lm_models = await detector.get_available_models()
                
                models_added = 0
                models_updated = 0
                
                for lm_model in lm_models:
                    if lm_model.inferred_info:
                        model_name = lm_model.id
                        
                        # Check if model already exists in registry
                        existing_model = self.get_model("generation", model_name)
                        
                        if existing_model:
                            # Update existing model with LM Studio status
                            existing_model.performance_notes.append(
                                f"LM Studio status: {lm_model.status.value}"
                            )
                            if lm_model.is_responsive and lm_model.response_time_ms:
                                existing_model.avg_latency_ms = lm_model.response_time_ms
                            models_updated += 1
                        else:
                            # Add new model to registry
                            self._models["generation"][model_name] = lm_model.inferred_info
                            models_added += 1
                        
                        logger.info(f"Integrated LM Studio model: {model_name}")
                
                return {
                    "success": True,
                    "models_added": models_added,
                    "models_updated": models_updated,
                    "total_lm_models": len(lm_models),
                    "lm_studio_url": lm_studio_url
                }
        
        except ImportError as e:
            logger.error(f"Cannot import LM Studio detector: {e}")
            return {
                "success": False,
                "error": "LM Studio detector not available",
                "models_added": 0,
                "models_updated": 0
            }
        
        except Exception as e:
            logger.error(f"Error integrating LM Studio models: {e}")
            return {
                "success": False,
                "error": str(e),
                "models_added": 0,
                "models_updated": 0
            }
    
    async def get_lm_studio_model_status(self, model_name: str, lm_studio_url: str = "http://localhost:1234/v1") -> Dict[str, Any]:
        """
        Get real-time status of a specific model in LM Studio.
        
        Args:
            model_name: Name of the model to check
            lm_studio_url: LM Studio API base URL
            
        Returns:
            Dictionary with model status information
        """
        try:
            from lm_studio_detector import validate_lm_studio_model
            return await validate_lm_studio_model(model_name, lm_studio_url)
        except ImportError:
            return {
                "model_id": model_name,
                "status": "unknown",
                "error_message": "LM Studio detector not available"
            }
        except Exception as e:
            return {
                "model_id": model_name,
                "status": "error",
                "error_message": str(e)
            }
    
    def get_lm_studio_fallback_models(self, preferred_model: str) -> List[str]:
        """
        Get fallback models for LM Studio when preferred model is not available.
        
        Args:
            preferred_model: The preferred model that's not available
            
        Returns:
            List of alternative model names from the registry
        """
        # Get all generation models from registry
        generation_models = self.get_models_by_type("generation")
        
        if not generation_models:
            return []
        
        # Sort by performance characteristics
        models_list = list(generation_models.values())
        
        # Prefer smaller, faster models as fallbacks
        models_list.sort(key=lambda m: (
            m.size.value,  # Prefer smaller models
            m.avg_latency_ms or float('inf'),  # Prefer faster models
            m.memory_mb  # Prefer lower memory usage
        ))
        
        # Return model names, excluding the preferred model
        fallbacks = []
        for model in models_list:
            if model.name != preferred_model:
                fallbacks.append(model.name)
        
        return fallbacks[:3]  # Return top 3 fallbacks


class ConfigurationLoader:
    """
    Configuration loading system that handles multiple configuration sources.
    
    This class implements a hierarchical configuration system with proper precedence:
    CLI arguments > Environment variables > Configuration files > Default values
    
    Supports YAML configuration files, environment variables with VINTAGE_STORY_ prefix,
    and CLI argument parsing with validation and sanitization.
    
    Addresses Requirements: 5.1, 5.2, 5.3, 5.4
    """
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        """
        Initialize the configuration loader.
        
        Args:
            logger: Optional logger instance for configuration loading messages
        """
        self.logger = logger or logging.getLogger(__name__)
        
        # Environment variable prefix for Vintage Story RAG configuration
        self.env_prefix = "VINTAGE_STORY_"
        
        # Mapping of configuration keys to environment variable names
        self.env_var_mapping = {
            # Embedding model configuration
            "embedding_model": "EMBEDDING_MODEL",
            "embedding_device": "EMBEDDING_DEVICE", 
            "embedding_backend": "EMBEDDING_BACKEND",
            
            # Reranking model configuration
            "reranker_model": "RERANKER_MODEL",
            "reranker_device": "RERANKER_DEVICE",
            "reranker_backend": "RERANKER_BACKEND",
            
            # LM Studio configuration (extending existing variables)
            "lm_studio_url": "LM_STUDIO_URL",
            "lm_studio_model": "LM_STUDIO_MODEL",
            "lm_studio_api_key": "LM_STUDIO_API_KEY",
            
            # Generation parameters
            "llm_temperature": "LLM_TEMPERATURE",
            "llm_max_tokens": "LLM_MAX_TOKENS",
            "llm_top_p": "LLM_TOP_P",
            
            # Retrieval parameters
            "retrieval_k": "RETRIEVAL_K",
            "rerank_k": "RERANK_K",
            
            # Performance settings
            "enable_performance_warnings": "ENABLE_PERFORMANCE_WARNINGS",
            "performance_target_ms": "PERFORMANCE_TARGET_MS",
            "memory_limit_mb": "MEMORY_LIMIT_MB"
        }
    
    def load_configuration(self, 
                         cli_args: Optional[Dict[str, Any]] = None,
                         config_file_path: Optional[str] = None,
                         validate: bool = True) -> ModelConfiguration:
        """
        Load configuration from multiple sources with proper precedence.
        
        Args:
            cli_args: Dictionary of CLI arguments (highest precedence)
            config_file_path: Path to YAML configuration file
            validate: Whether to validate the final configuration
            
        Returns:
            ModelConfiguration object with merged configuration
            
        Raises:
            ValueError: If configuration validation fails
            FileNotFoundError: If specified config file doesn't exist
            yaml.YAMLError: If YAML parsing fails
        """
        self.logger.info("Loading configuration from multiple sources...")
        
        # Start with default configuration
        config_dict = self._get_default_configuration()
        
        # Load and merge configuration file (if specified)
        if config_file_path:
            file_config = self._load_from_file(config_file_path)
            config_dict = self._merge_configurations(config_dict, file_config, "file")
        
        # Load and merge environment variables
        env_config = self._load_from_environment()
        config_dict = self._merge_configurations(config_dict, env_config, "environment")
        
        # Load and merge CLI arguments (highest precedence)
        if cli_args:
            cli_config = self._normalize_cli_args(cli_args)
            config_dict = self._merge_configurations(config_dict, cli_config, "cli")
        
        # Sanitize and validate configuration
        if validate:
            config_dict = self._sanitize_configuration(config_dict)
            self._validate_configuration_dict(config_dict)
        
        # Create ModelConfiguration object
        try:
            config = ModelConfiguration(**config_dict)
            self.logger.info(f"✅ Configuration loaded successfully (source: {config.config_source})")
            return config
        except Exception as e:
            self.logger.error(f"❌ Failed to create ModelConfiguration: {e}")
            raise ValueError(f"Invalid configuration: {e}")
    
    def _get_default_configuration(self) -> Dict[str, Any]:
        """Get default configuration values."""
        return {
            # Embedding model configuration
            "embedding_model": "all-MiniLM-L6-v2",
            "embedding_device": None,
            "embedding_backend": "pytorch",
            
            # Reranking model configuration
            "reranker_model": "cross-encoder/ms-marco-MiniLM-L6-v2",
            "reranker_device": None,
            "reranker_backend": "pytorch",
            
            # LM Studio configuration
            "lm_studio_url": "http://localhost:1234/v1",
            "lm_studio_model": "qwen3-4b-instruct",
            "lm_studio_api_key": "lm-studio",
            
            # Generation parameters
            "llm_temperature": 0.7,
            "llm_max_tokens": 500,
            "llm_top_p": 0.8,
            
            # Retrieval parameters
            "retrieval_k": 10,
            "rerank_k": 5,
            
            # Performance settings
            "enable_performance_warnings": True,
            "performance_target_ms": 100.0,
            "memory_limit_mb": 4096,
            
            # Configuration metadata
            "config_source": "default",
            "config_file_path": None
        }
    
    def _load_from_file(self, config_file_path: str) -> Dict[str, Any]:
        """
        Load configuration from YAML file with proper error handling.
        
        Args:
            config_file_path: Path to YAML configuration file
            
        Returns:
            Dictionary of configuration values from file
            
        Raises:
            FileNotFoundError: If config file doesn't exist
            yaml.YAMLError: If YAML parsing fails
        """
        config_path = Path(config_file_path)
        
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_file_path}")
        
        self.logger.info(f"📄 Loading configuration from file: {config_file_path}")
        
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                file_content = yaml.safe_load(f)
            
            if not file_content:
                self.logger.warning(f"⚠️ Configuration file is empty: {config_file_path}")
                return {}
            
            # Flatten nested YAML structure to match ModelConfiguration fields
            flattened_config = self._flatten_yaml_config(file_content)
            
            self.logger.info(f"✅ Loaded {len(flattened_config)} configuration values from file")
            return flattened_config
            
        except yaml.YAMLError as e:
            self.logger.error(f"❌ Failed to parse YAML file {config_file_path}: {e}")
            raise yaml.YAMLError(f"Invalid YAML in configuration file: {e}")
        except Exception as e:
            self.logger.error(f"❌ Failed to read configuration file {config_file_path}: {e}")
            raise
    
    def _flatten_yaml_config(self, yaml_content: Dict[str, Any]) -> Dict[str, Any]:
        """
        Flatten nested YAML configuration to match ModelConfiguration fields.
        
        Supports both flat and nested YAML structures:
        
        Flat structure:
          embedding_model: "all-MiniLM-L6-v2"
          reranker_model: "cross-encoder/ms-marco-MiniLM-L6-v2"
        
        Nested structure:
          models:
            embedding:
              name: "all-MiniLM-L6-v2"
              device: "auto"
              backend: "pytorch"
            reranker:
              name: "cross-encoder/ms-marco-MiniLM-L6-v2"
              device: "auto"
              backend: "pytorch"
            generation:
              lm_studio_url: "http://localhost:1234/v1"
              model_name: "qwen3-4b-instruct"
          performance:
            enable_warnings: true
            target_latency_ms: 100
        
        Args:
            yaml_content: Parsed YAML content
            
        Returns:
            Flattened configuration dictionary
        """
        flattened = {}
        
        # Handle nested structure
        if "models" in yaml_content:
            models = yaml_content["models"]
            
            # Embedding model configuration
            if "embedding" in models:
                embedding = models["embedding"]
                if "name" in embedding:
                    flattened["embedding_model"] = embedding["name"]
                if "device" in embedding:
                    flattened["embedding_device"] = embedding["device"]
                if "backend" in embedding:
                    flattened["embedding_backend"] = embedding["backend"]
            
            # Reranking model configuration
            if "reranker" in models:
                reranker = models["reranker"]
                if "name" in reranker:
                    flattened["reranker_model"] = reranker["name"]
                if "device" in reranker:
                    flattened["reranker_device"] = reranker["device"]
                if "backend" in reranker:
                    flattened["reranker_backend"] = reranker["backend"]
            
            # Generation model configuration
            if "generation" in models:
                generation = models["generation"]
                if "lm_studio_url" in generation:
                    flattened["lm_studio_url"] = generation["lm_studio_url"]
                if "model_name" in generation:
                    flattened["lm_studio_model"] = generation["model_name"]
                if "api_key" in generation:
                    flattened["lm_studio_api_key"] = generation["api_key"]
                if "temperature" in generation:
                    flattened["llm_temperature"] = generation["temperature"]
                if "max_tokens" in generation:
                    flattened["llm_max_tokens"] = generation["max_tokens"]
                if "top_p" in generation:
                    flattened["llm_top_p"] = generation["top_p"]
        
        # Handle performance configuration
        if "performance" in yaml_content:
            performance = yaml_content["performance"]
            if "enable_warnings" in performance:
                flattened["enable_performance_warnings"] = performance["enable_warnings"]
            if "target_latency_ms" in performance:
                flattened["performance_target_ms"] = performance["target_latency_ms"]
            if "memory_limit_mb" in performance:
                flattened["memory_limit_mb"] = performance["memory_limit_mb"]
        
        # Handle retrieval configuration
        if "retrieval" in yaml_content:
            retrieval = yaml_content["retrieval"]
            if "k" in retrieval:
                flattened["retrieval_k"] = retrieval["k"]
            if "rerank_k" in retrieval:
                flattened["rerank_k"] = retrieval["rerank_k"]
        
        # Handle flat structure (direct key-value pairs)
        for key, value in yaml_content.items():
            if key not in ["models", "performance", "retrieval"] and isinstance(value, (str, int, float, bool)):
                flattened[key] = value
        
        return flattened
    
    def _load_from_environment(self) -> Dict[str, Any]:
        """
        Load configuration from environment variables with VINTAGE_STORY_ prefix.
        
        Extends existing environment variables (VECTOR_STORE_DIR, LM_STUDIO_URL, LM_STUDIO_MODEL)
        and adds new ones for comprehensive model configuration.
        
        Returns:
            Dictionary of configuration values from environment variables
        """
        env_config = {}
        
        self.logger.info("🌍 Loading configuration from environment variables...")
        
        # Check each mapped environment variable
        for config_key, env_var_suffix in self.env_var_mapping.items():
            # Try with VINTAGE_STORY_ prefix first
            env_var_name = f"{self.env_prefix}{env_var_suffix}"
            env_value = os.getenv(env_var_name)
            
            # For backward compatibility, also check without prefix for specific variables
            if env_value is None and env_var_suffix in ["VECTOR_STORE_DIR", "LM_STUDIO_URL", "LM_STUDIO_MODEL"]:
                env_value = os.getenv(env_var_suffix)
            
            if env_value is not None:
                # Convert string values to appropriate types
                converted_value = self._convert_env_value(env_value, config_key)
                env_config[config_key] = converted_value
                self.logger.debug(f"  {env_var_name}: {converted_value}")
        
        if env_config:
            self.logger.info(f"✅ Loaded {len(env_config)} configuration values from environment")
        else:
            self.logger.info("ℹ️ No environment variables found")
        
        return env_config
    
    def _convert_env_value(self, env_value: str, config_key: str) -> Any:
        """
        Convert environment variable string values to appropriate types.
        
        Args:
            env_value: String value from environment variable
            config_key: Configuration key to determine expected type
            
        Returns:
            Converted value with appropriate type
        """
        # Boolean values
        if config_key in ["enable_performance_warnings"]:
            return env_value.lower() in ("true", "1", "yes", "on")
        
        # Float values
        elif config_key in ["llm_temperature", "llm_top_p", "performance_target_ms"]:
            try:
                return float(env_value)
            except ValueError:
                self.logger.warning(f"⚠️ Invalid float value for {config_key}: {env_value}")
                return env_value
        
        # Integer values
        elif config_key in ["llm_max_tokens", "retrieval_k", "rerank_k", "memory_limit_mb"]:
            try:
                return int(env_value)
            except ValueError:
                self.logger.warning(f"⚠️ Invalid integer value for {config_key}: {env_value}")
                return env_value
        
        # String values (default)
        else:
            return env_value
    
    def _normalize_cli_args(self, cli_args: Dict[str, Any]) -> Dict[str, Any]:
        """
        Normalize CLI arguments to match ModelConfiguration field names.
        
        Args:
            cli_args: Dictionary of CLI arguments
            
        Returns:
            Normalized configuration dictionary
        """
        normalized = {}
        
        # Mapping of CLI argument names to configuration field names
        cli_mapping = {
            "embedding_model": "embedding_model",
            "embedding_device": "embedding_device",
            "embedding_backend": "embedding_backend",
            "reranker_model": "reranker_model", 
            "reranker_device": "reranker_device",
            "reranker_backend": "reranker_backend",
            "lm_studio_url": "lm_studio_url",
            "lm_studio_model": "lm_studio_model",
            "model": "lm_studio_model",  # CLI uses --model for LM Studio model
            "config_file": "config_file_path",
            "performance_warnings": "enable_performance_warnings",
            "performance_target": "performance_target_ms",
            "memory_limit": "memory_limit_mb",
            # Direct field name mappings for testing and programmatic use
            "performance_target_ms": "performance_target_ms",
            "memory_limit_mb": "memory_limit_mb",
            "llm_temperature": "llm_temperature",
            "llm_max_tokens": "llm_max_tokens",
            "llm_top_p": "llm_top_p",
            "retrieval_k": "retrieval_k",
            "rerank_k": "rerank_k",
            "enable_performance_warnings": "enable_performance_warnings"
        }
        
        for cli_key, config_key in cli_mapping.items():
            if cli_key in cli_args and cli_args[cli_key] is not None:
                normalized[config_key] = cli_args[cli_key]
        
        return normalized
    
    def _merge_configurations(self, base_config: Dict[str, Any], 
                            new_config: Dict[str, Any], 
                            source: str) -> Dict[str, Any]:
        """
        Merge configuration dictionaries with proper precedence.
        
        Args:
            base_config: Base configuration dictionary
            new_config: New configuration to merge (takes precedence)
            source: Source name for logging
            
        Returns:
            Merged configuration dictionary
        """
        merged = base_config.copy()
        
        for key, value in new_config.items():
            if value is not None:  # Only override with non-None values
                if key in merged and merged[key] != value:
                    self.logger.debug(f"  Overriding {key}: {merged[key]} -> {value} (from {source})")
                merged[key] = value
                merged["config_source"] = source
        
        return merged
    
    def _sanitize_configuration(self, config_dict: Dict[str, Any]) -> Dict[str, Any]:
        """
        Sanitize configuration values to ensure they are valid.
        
        Args:
            config_dict: Configuration dictionary to sanitize
            
        Returns:
            Sanitized configuration dictionary
        """
        sanitized = config_dict.copy()
        
        # Sanitize device values
        for device_key in ["embedding_device", "reranker_device"]:
            if device_key in sanitized and sanitized[device_key]:
                device_value = str(sanitized[device_key]).lower()
                if device_value in ["auto", "cpu", "cuda", "gpu"]:
                    sanitized[device_key] = device_value if device_value != "gpu" else "cuda"
                else:
                    self.logger.warning(f"⚠️ Invalid device value '{sanitized[device_key]}', using 'auto'")
                    sanitized[device_key] = "auto"
        
        # Sanitize backend values
        for backend_key in ["embedding_backend", "reranker_backend"]:
            if backend_key in sanitized and sanitized[backend_key]:
                backend_value = str(sanitized[backend_key]).lower()
                if backend_value in ["pytorch", "onnx", "openvino"]:
                    sanitized[backend_key] = backend_value
                else:
                    self.logger.warning(f"⚠️ Invalid backend value '{sanitized[backend_key]}', using 'pytorch'")
                    sanitized[backend_key] = "pytorch"
        
        # Sanitize URL values - only add protocol to valid-looking URLs
        if "lm_studio_url" in sanitized and sanitized["lm_studio_url"]:
            url = sanitized["lm_studio_url"]
            if not url.startswith(("http://", "https://")):
                # Only add protocol if it looks like a valid host:port format
                if (":" in url and 
                    not url.startswith(("ftp://", "file://")) and 
                    ("localhost" in url or "127.0.0.1" in url or "." in url.split(":")[0])):
                    self.logger.warning(f"⚠️ LM Studio URL missing protocol, adding http://: {url}")
                    sanitized["lm_studio_url"] = f"http://{url}"
        
        # Sanitize numeric ranges
        numeric_ranges = {
            "llm_temperature": (0.0, 2.0),
            "llm_top_p": (0.0, 1.0),
            "llm_max_tokens": (1, 8192),
            "retrieval_k": (1, 100),
            "rerank_k": (1, 50),
            "performance_target_ms": (1.0, 10000.0),
            "memory_limit_mb": (100, 32768)
        }
        
        for key, (min_val, max_val) in numeric_ranges.items():
            if key in sanitized and sanitized[key] is not None:
                value = sanitized[key]
                if value < min_val:
                    self.logger.warning(f"⚠️ {key} value {value} below minimum {min_val}, clamping")
                    sanitized[key] = min_val
                elif value > max_val:
                    self.logger.warning(f"⚠️ {key} value {value} above maximum {max_val}, clamping")
                    sanitized[key] = max_val
        
        return sanitized
    
    def _validate_configuration_dict(self, config_dict: Dict[str, Any]) -> None:
        """
        Validate configuration dictionary for required fields and consistency.
        
        Args:
            config_dict: Configuration dictionary to validate
            
        Raises:
            ValueError: If validation fails
        """
        required_fields = [
            "embedding_model", "reranker_model", "lm_studio_url", "lm_studio_model"
        ]
        
        missing_fields = []
        for field in required_fields:
            if field not in config_dict or config_dict[field] is None:
                missing_fields.append(field)
        
        if missing_fields:
            raise ValueError(f"Missing required configuration fields: {missing_fields}")
        
        # Validate model names are not empty
        model_fields = ["embedding_model", "reranker_model", "lm_studio_model"]
        for field in model_fields:
            if field in config_dict and not str(config_dict[field]).strip():
                raise ValueError(f"Model name cannot be empty: {field}")
        
        # Validate URL format
        if "lm_studio_url" in config_dict:
            url = config_dict["lm_studio_url"]
            if not isinstance(url, str) or not url.startswith(("http://", "https://")):
                raise ValueError(f"Invalid LM Studio URL format: {url}")
        
        self.logger.info("✅ Configuration validation passed")
    
    def save_configuration(self, config: ModelConfiguration, file_path: str) -> None:
        """
        Save configuration to YAML file.
        
        Args:
            config: ModelConfiguration object to save
            file_path: Path where to save the configuration file
            
        Raises:
            IOError: If file cannot be written
        """
        config_dict = {
            "models": {
                "embedding": {
                    "name": config.embedding_model,
                    "device": config.embedding_device,
                    "backend": config.embedding_backend.value if hasattr(config.embedding_backend, 'value') else config.embedding_backend
                },
                "reranker": {
                    "name": config.reranker_model,
                    "device": config.reranker_device,
                    "backend": config.reranker_backend.value if hasattr(config.reranker_backend, 'value') else config.reranker_backend
                },
                "generation": {
                    "lm_studio_url": config.lm_studio_url,
                    "model_name": config.lm_studio_model,
                    "api_key": config.lm_studio_api_key,
                    "temperature": config.llm_temperature,
                    "max_tokens": config.llm_max_tokens,
                    "top_p": config.llm_top_p
                }
            },
            "retrieval": {
                "k": config.retrieval_k,
                "rerank_k": config.rerank_k
            },
            "performance": {
                "enable_warnings": config.enable_performance_warnings,
                "target_latency_ms": config.performance_target_ms,
                "memory_limit_mb": config.memory_limit_mb
            }
        }
        
        try:
            config_path = Path(file_path)
            config_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(config_path, 'w', encoding='utf-8') as f:
                yaml.dump(config_dict, f, default_flow_style=False, indent=2, sort_keys=False)
            
            self.logger.info(f"✅ Configuration saved to: {file_path}")
            
        except Exception as e:
            self.logger.error(f"❌ Failed to save configuration to {file_path}: {e}")
            raise IOError(f"Cannot save configuration file: {e}")
    
    def create_sample_config_file(self, file_path: str) -> None:
        """
        Create a sample configuration file with all available options and documentation.
        
        Args:
            file_path: Path where to create the sample configuration file
        """
        sample_config = """# Vintage Story RAG Model Configuration
# This file demonstrates all available configuration options

models:
  embedding:
    name: "all-MiniLM-L6-v2"  # Fast, small embedding model
    device: "auto"  # auto, cpu, cuda
    backend: "pytorch"  # pytorch, onnx, openvino
    
  reranker:
    name: "cross-encoder/ms-marco-MiniLM-L6-v2"  # Fast reranking model
    device: "auto"  # auto, cpu, cuda
    backend: "pytorch"  # pytorch, onnx, openvino
    
  generation:
    lm_studio_url: "http://localhost:1234/v1"  # LM Studio API endpoint
    model_name: "qwen3-4b-instruct"  # Model name in LM Studio
    api_key: "lm-studio"  # API key (LM Studio doesn't require real key)
    temperature: 0.7  # Generation temperature (0.0-2.0)
    max_tokens: 500  # Maximum tokens to generate
    top_p: 0.8  # Top-p sampling (0.0-1.0)

retrieval:
  k: 10  # Number of documents to retrieve
  rerank_k: 5  # Number of documents to rerank

performance:
  enable_warnings: true  # Show performance warnings
  target_latency_ms: 100.0  # Target response time in milliseconds
  memory_limit_mb: 4096  # Memory limit in megabytes

# Alternative flat configuration format:
# embedding_model: "all-MiniLM-L6-v2"
# reranker_model: "cross-encoder/ms-marco-MiniLM-L6-v2"
# lm_studio_url: "http://localhost:1234/v1"
# lm_studio_model: "qwen3-4b-instruct"
"""
        
        try:
            config_path = Path(file_path)
            config_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(config_path, 'w', encoding='utf-8') as f:
                f.write(sample_config)
            
            self.logger.info(f"✅ Sample configuration file created: {file_path}")
            
        except Exception as e:
            self.logger.error(f"❌ Failed to create sample config file {file_path}: {e}")
            raise IOError(f"Cannot create sample configuration file: {e}")


# Type aliases for better code readability
ModelConfigDict = Dict[str, Any]
ConfigurationSource = str  # "default", "file", "environment", "cli"