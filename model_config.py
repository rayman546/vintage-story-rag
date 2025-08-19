#!/usr/bin/env python3
"""
Model Configuration Infrastructure for Vintage Story RAG System

This module provides the core infrastructure for dynamic model configuration,
including dataclasses for model settings, metadata, validation results, and
performance profiles.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from enum import Enum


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


# Type aliases for better code readability
ModelConfigDict = Dict[str, Any]
ModelRegistry = Dict[str, Dict[str, ModelInfo]]
ConfigurationSource = str  # "default", "file", "environment", "cli"