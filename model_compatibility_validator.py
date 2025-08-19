#!/usr/bin/env python3
"""
Model Compatibility Validation System for Vintage Story RAG System

This module provides comprehensive model compatibility validation including:
- Vector store compatibility checking for embedding model changes
- Dimension mismatch detection and resolution suggestions
- Model format compatibility validation (pytorch, onnx, openvino)
- Hardware compatibility checking (CPU vs GPU requirements)
- Compatibility matrix documentation for supported model combinations

Addresses Requirements: 1.4, 6.3, 7.3, 7.4
"""

import logging
import os
import json
import sqlite3
import asyncio
import platform
from typing import Dict, List, Optional, Tuple, Any, Set
from pathlib import Path
from dataclasses import dataclass, field
from enum import Enum
import torch
import numpy as np
import psutil

# Import our model configuration classes
from model_config import (
    ModelConfiguration, ModelInfo, ValidationResult, PerformanceProfile,
    ModelRegistry, ModelSize, ModelSpeed, ModelBackend
)

logger = logging.getLogger(__name__)


class CompatibilityLevel(Enum):
    """Compatibility levels for model combinations."""
    FULLY_COMPATIBLE = "fully_compatible"
    COMPATIBLE_WITH_WARNINGS = "compatible_with_warnings"
    INCOMPATIBLE = "incompatible"
    UNKNOWN = "unknown"


class HardwareType(Enum):
    """Hardware types for compatibility checking."""
    CPU_ONLY = "cpu_only"
    GPU_NVIDIA = "gpu_nvidia"
    GPU_AMD = "gpu_amd"
    GPU_INTEL = "gpu_intel"
    MIXED = "mixed"


@dataclass
class VectorStoreInfo:
    """Information about an existing vector store."""
    path: Path
    embedding_dimension: Optional[int] = None
    model_name: Optional[str] = None
    total_vectors: Optional[int] = None
    created_date: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CompatibilityIssue:
    """Represents a compatibility issue between models or with hardware."""
    issue_type: str  # "dimension_mismatch", "backend_incompatible", "hardware_insufficient", etc.
    severity: str  # "error", "warning", "info"
    description: str
    affected_components: List[str]
    resolution_suggestions: List[str] = field(default_factory=list)
    alternative_configs: List[str] = field(default_factory=list)


@dataclass
class CompatibilityMatrix:
    """Compatibility matrix for model combinations."""
    embedding_models: List[str]
    reranker_models: List[str]
    backends: List[str]
    compatibility_map: Dict[str, Dict[str, CompatibilityLevel]] = field(default_factory=dict)
    known_issues: Dict[str, List[str]] = field(default_factory=dict)
    recommended_combinations: List[Dict[str, str]] = field(default_factory=list)


class ModelCompatibilityValidator:
    """
    Comprehensive model compatibility validation system.
    
    This class provides validation for:
    - Vector store compatibility with embedding model changes
    - Dimension mismatch detection and resolution
    - Model format compatibility (PyTorch, ONNX, OpenVINO)
    - Hardware compatibility (CPU vs GPU requirements)
    - Model combination compatibility matrix
    
    Addresses Requirements: 1.4, 6.3, 7.3, 7.4
    """
    
    def __init__(self, model_registry: Optional[ModelRegistry] = None):
        """
        Initialize the compatibility validator.
        
        Args:
            model_registry: Optional ModelRegistry instance. If None, creates a new one.
        """
        self.model_registry = model_registry or ModelRegistry()
        
        # Initialize compatibility matrix
        self.compatibility_matrix = self._initialize_compatibility_matrix()
        
        # Hardware detection
        self.hardware_info = self._detect_hardware()
        
        # Vector store paths to check
        self.vector_store_paths = [
            Path("chroma_vs_wiki"),
            Path("test_chroma_vs_wiki"),
            Path.cwd() / "chroma_vs_wiki",
            Path.cwd() / "test_chroma_vs_wiki"
        ]
        
        logger.info("🔧 Model compatibility validator initialized")
    
    def validate_model_compatibility(self, config: ModelConfiguration) -> ValidationResult:
        """
        Perform comprehensive compatibility validation for a model configuration.
        
        Args:
            config: ModelConfiguration to validate
            
        Returns:
            ValidationResult with detailed compatibility information
        """
        result = ValidationResult()
        
        try:
            # 1. Check vector store compatibility
            self._check_vector_store_compatibility(config, result)
            
            # 2. Check dimension compatibility
            self._check_dimension_compatibility(config, result)
            
            # 3. Check model format compatibility
            self._check_model_format_compatibility(config, result)
            
            # 4. Check hardware compatibility
            self._check_hardware_compatibility(config, result)
            
            # 5. Check model combination compatibility
            self._check_model_combination_compatibility(config, result)
            
            # 6. Generate compatibility recommendations
            self._generate_compatibility_recommendations(config, result)
            
            logger.info(f"Model compatibility validation completed: {result.get_summary()}")
            
        except Exception as e:
            logger.error(f"Error during compatibility validation: {e}")
            result.add_error(f"Compatibility validation failed: {str(e)}")
        
        return result
    
    def _check_vector_store_compatibility(self, config: ModelConfiguration, result: ValidationResult):
        """Check compatibility with existing vector stores."""
        
        # Find existing vector stores
        existing_stores = self._find_existing_vector_stores()
        
        if not existing_stores:
            result.add_recommendation("No existing vector stores found. New embedding model will work without issues.")
            return
        
        embedding_info = self.model_registry.get_model("embedding", config.embedding_model)
        
        for store in existing_stores:
            if store.embedding_dimension and embedding_info and embedding_info.dimensions:
                if store.embedding_dimension != embedding_info.dimensions:
                    result.add_compatibility_issue(
                        f"Dimension mismatch: Vector store at '{store.path}' has {store.embedding_dimension} "
                        f"dimensions, but embedding model '{config.embedding_model}' produces "
                        f"{embedding_info.dimensions} dimensions"
                    )
                    result.add_recommendation(
                        f"To use '{config.embedding_model}', you must re-ingest data or use a model "
                        f"with {store.embedding_dimension} dimensions"
                    )
                else:
                    result.add_recommendation(
                        f"✅ Embedding dimensions match for vector store at '{store.path}' "
                        f"({store.embedding_dimension} dimensions)"
                    )
            
            if store.model_name and store.model_name != config.embedding_model:
                result.add_warning(
                    f"Vector store at '{store.path}' was created with model '{store.model_name}', "
                    f"but you're configuring '{config.embedding_model}'. Consider re-ingesting "
                    f"data for optimal performance."
                )
    
    def _check_dimension_compatibility(self, config: ModelConfiguration, result: ValidationResult):
        """Check for dimension mismatches between models and provide resolution suggestions."""
        
        embedding_info = self.model_registry.get_model("embedding", config.embedding_model)
        
        if not embedding_info or not embedding_info.dimensions:
            result.add_warning(f"Cannot determine dimensions for embedding model '{config.embedding_model}'")
            return
        
        # Check for common dimension compatibility issues
        dimensions = embedding_info.dimensions
        
        # Warn about non-standard dimensions
        standard_dimensions = [128, 256, 384, 512, 768, 1024, 1536, 2048]
        if dimensions not in standard_dimensions:
            result.add_warning(
                f"Embedding model '{config.embedding_model}' uses non-standard dimensions ({dimensions}). "
                f"This may cause compatibility issues with some vector databases."
            )
        
        # Check if dimensions are suitable for the use case
        if dimensions < 256:
            result.add_performance_warning(
                f"Low-dimensional embeddings ({dimensions}D) may have reduced semantic quality. "
                f"Consider models with 384+ dimensions for better accuracy."
            )
        elif dimensions > 1024:
            result.add_performance_warning(
                f"High-dimensional embeddings ({dimensions}D) require more memory and compute. "
                f"Consider smaller dimensions if performance is critical."
            )
        
        # Provide dimension-based recommendations
        if dimensions == 384:
            result.add_recommendation("✅ 384-dimensional embeddings provide good balance of quality and performance")
        elif dimensions == 768:
            result.add_recommendation("✅ 768-dimensional embeddings provide high quality with moderate resource usage")
    
    def _check_model_format_compatibility(self, config: ModelConfiguration, result: ValidationResult):
        """Check compatibility of model formats (PyTorch, ONNX, OpenVINO) with system."""
        
        # Check embedding model backend compatibility
        self._check_backend_compatibility(
            config.embedding_model, 
            config.embedding_backend, 
            "embedding", 
            result
        )
        
        # Check reranker model backend compatibility
        self._check_backend_compatibility(
            config.reranker_model, 
            config.reranker_backend, 
            "reranker", 
            result
        )
    
    def _check_backend_compatibility(self, model_name: str, backend: ModelBackend, 
                                   model_type: str, result: ValidationResult):
        """Check if a specific backend is compatible with the system."""
        
        backend_str = backend.value
        
        if backend_str == "pytorch":
            # PyTorch should always be available
            try:
                import torch
                result.add_recommendation(f"✅ PyTorch backend available for {model_type} model")
            except ImportError:
                result.add_error(f"PyTorch not available but required for {model_type} model '{model_name}'")
                result.add_recommendation("Install PyTorch: pip install torch")
        
        elif backend_str == "onnx":
            # Check ONNX Runtime availability
            try:
                import onnxruntime
                
                # Check for GPU support if needed
                try:
                    import torch
                    if torch.cuda.is_available():
                        providers = onnxruntime.get_available_providers()
                        if 'CUDAExecutionProvider' in providers:
                            result.add_recommendation(f"✅ ONNX Runtime with CUDA support available for {model_type} model")
                        else:
                            result.add_warning(f"ONNX Runtime available but without CUDA support for {model_type} model")
                            result.add_recommendation("Install ONNX Runtime GPU: pip install onnxruntime-gpu")
                    else:
                        result.add_recommendation(f"✅ ONNX Runtime (CPU) available for {model_type} model")
                except ImportError:
                    result.add_recommendation(f"✅ ONNX Runtime (CPU) available for {model_type} model")
                    
            except ImportError:
                result.add_error(f"ONNX Runtime not available but required for {model_type} model '{model_name}'")
                result.add_recommendation("Install ONNX Runtime: pip install onnxruntime")
        
        elif backend_str == "openvino":
            # Check OpenVINO availability
            try:
                import optimum.intel
                result.add_recommendation(f"✅ OpenVINO backend available for {model_type} model")
                
                # Check for specific hardware optimizations
                try:
                    if platform.processor().lower().find('intel') != -1:
                        result.add_recommendation(f"Intel CPU detected - OpenVINO should provide good performance for {model_type} model")
                except:
                    pass  # Platform detection might fail on some systems
                
            except ImportError:
                result.add_error(f"OpenVINO not available but required for {model_type} model '{model_name}'")
                result.add_recommendation("Install OpenVINO support: pip install optimum[intel]")
    
    def _check_hardware_compatibility(self, config: ModelConfiguration, result: ValidationResult):
        """Check hardware compatibility for the specified models and devices."""
        
        # Check device specifications
        embedding_device = config.embedding_device or "auto"
        reranker_device = config.reranker_device or "auto"
        
        # Get model information for hardware requirements
        embedding_info = self.model_registry.get_model("embedding", config.embedding_model)
        reranker_info = self.model_registry.get_model("reranker", config.reranker_model)
        
        # Check GPU availability and compatibility
        if "cuda" in embedding_device.lower() or "cuda" in reranker_device.lower():
            self._check_gpu_compatibility(config, result)
        
        # Check memory requirements
        self._check_memory_requirements(embedding_info, reranker_info, result)
        
        # Check CPU compatibility
        self._check_cpu_compatibility(config, result)
    
    def _check_gpu_compatibility(self, config: ModelConfiguration, result: ValidationResult):
        """Check GPU compatibility and requirements."""
        
        if not torch.cuda.is_available():
            result.add_error("CUDA device requested but CUDA is not available on this system")
            result.add_recommendation("Install CUDA drivers or use CPU device")
            return
        
        gpu_count = torch.cuda.device_count()
        if gpu_count == 0:
            result.add_error("CUDA device requested but no CUDA devices found")
            result.add_recommendation("Check CUDA installation or use CPU device")
            return
        
        # Check GPU memory
        for i in range(gpu_count):
            gpu_memory_mb = torch.cuda.get_device_properties(i).total_memory // (1024 * 1024)
            result.add_recommendation(f"GPU {i}: {gpu_memory_mb}MB memory available")
            
            if gpu_memory_mb < 2000:  # Less than 2GB
                result.add_warning(f"GPU {i} has limited memory ({gpu_memory_mb}MB). Large models may not fit.")
        
        # Check CUDA compute capability
        for i in range(gpu_count):
            props = torch.cuda.get_device_properties(i)
            compute_capability = f"{props.major}.{props.minor}"
            result.add_recommendation(f"GPU {i}: Compute capability {compute_capability}")
            
            if props.major < 6:  # Very old GPU
                result.add_warning(f"GPU {i} has old compute capability ({compute_capability}). Performance may be limited.")
    
    def _check_memory_requirements(self, embedding_info: Optional[ModelInfo], 
                                 reranker_info: Optional[ModelInfo], result: ValidationResult):
        """Check if system has sufficient memory for the models."""
        
        system_memory_mb = psutil.virtual_memory().total // (1024 * 1024)
        available_memory_mb = psutil.virtual_memory().available // (1024 * 1024)
        
        total_model_memory = 0
        
        if embedding_info:
            total_model_memory += embedding_info.memory_mb
        if reranker_info:
            total_model_memory += reranker_info.memory_mb
        
        # Add estimated overhead (OS, other processes, etc.)
        estimated_overhead = 1000  # 1GB overhead
        total_required_memory = total_model_memory + estimated_overhead
        
        if total_required_memory > available_memory_mb:
            result.add_error(
                f"Insufficient memory: Models require ~{total_model_memory}MB, "
                f"but only {available_memory_mb}MB available"
            )
            result.add_recommendation("Close other applications or use smaller models")
        elif total_required_memory > available_memory_mb * 0.8:
            result.add_warning(
                f"High memory usage: Models will use ~{total_model_memory}MB "
                f"of {available_memory_mb}MB available"
            )
        else:
            result.add_recommendation(
                f"✅ Sufficient memory: Models require ~{total_model_memory}MB, "
                f"{available_memory_mb}MB available"
            )
    
    def _check_cpu_compatibility(self, config: ModelConfiguration, result: ValidationResult):
        """Check CPU compatibility and performance characteristics."""
        
        cpu_count = psutil.cpu_count(logical=False)  # Physical cores
        logical_cpu_count = psutil.cpu_count(logical=True)  # Logical cores
        
        result.add_recommendation(f"CPU: {cpu_count} physical cores, {logical_cpu_count} logical cores")
        
        # Check for specific CPU features that can improve performance
        if platform.processor().lower().find('intel') != -1:
            result.add_recommendation("Intel CPU detected - consider OpenVINO backend for optimization")
        
        if cpu_count < 4:
            result.add_warning("Limited CPU cores may impact performance with large models")
        elif cpu_count >= 8:
            result.add_recommendation("✅ Sufficient CPU cores for good performance")
    
    def _check_model_combination_compatibility(self, config: ModelConfiguration, result: ValidationResult):
        """Check compatibility between different model combinations."""
        
        # Check if the combination is in our compatibility matrix
        combo_key = f"{config.embedding_model}+{config.reranker_model}"
        
        if combo_key in self.compatibility_matrix.known_issues:
            issues = self.compatibility_matrix.known_issues[combo_key]
            for issue in issues:
                result.add_compatibility_issue(f"Known issue with model combination: {issue}")
        
        # Check for recommended combinations
        for recommended in self.compatibility_matrix.recommended_combinations:
            if (recommended.get("embedding") == config.embedding_model and 
                recommended.get("reranker") == config.reranker_model):
                result.add_recommendation("✅ This model combination is recommended for optimal performance")
                break
    
    def _generate_compatibility_recommendations(self, config: ModelConfiguration, result: ValidationResult):
        """Generate recommendations for improving compatibility."""
        
        # Recommend compatible model combinations
        if result.compatibility_issues:
            self._recommend_compatible_alternatives(config, result)
        
        # Recommend optimal backends for current hardware
        self._recommend_optimal_backends(config, result)
        
        # Recommend hardware optimizations
        self._recommend_hardware_optimizations(config, result)
    
    def _recommend_compatible_alternatives(self, config: ModelConfiguration, result: ValidationResult):
        """Recommend alternative model combinations that are more compatible."""
        
        # Find models with same dimensions as current embedding model
        embedding_info = self.model_registry.get_model("embedding", config.embedding_model)
        
        if embedding_info and embedding_info.dimensions:
            compatible_embeddings = []
            for model_name, model_info in self.model_registry.get_models_by_type("embedding").items():
                if (model_info.dimensions == embedding_info.dimensions and 
                    model_name != config.embedding_model):
                    compatible_embeddings.append(model_name)
            
            if compatible_embeddings:
                result.add_recommendation(
                    f"Alternative embedding models with same dimensions ({embedding_info.dimensions}D): "
                    f"{', '.join(compatible_embeddings[:3])}"
                )
        
        # Recommend faster alternatives if performance is an issue
        if any("performance" in warning.lower() for warning in result.performance_warnings):
            fast_embeddings = self.model_registry.get_fastest_models("embedding", limit=2)
            fast_rerankers = self.model_registry.get_fastest_models("reranker", limit=2)
            
            if fast_embeddings:
                result.add_recommendation(
                    f"For better performance, consider faster embedding models: "
                    f"{', '.join([m.name for m in fast_embeddings])}"
                )
            
            if fast_rerankers:
                result.add_recommendation(
                    f"For better performance, consider faster reranker models: "
                    f"{', '.join([m.name for m in fast_rerankers])}"
                )
    
    def _recommend_optimal_backends(self, config: ModelConfiguration, result: ValidationResult):
        """Recommend optimal backends based on hardware."""
        
        # Recommend ONNX for production deployments
        if self.hardware_info == HardwareType.CPU_ONLY:
            if config.embedding_backend != ModelBackend.ONNX:
                result.add_recommendation("Consider ONNX backend for better CPU performance")
            if config.reranker_backend != ModelBackend.ONNX:
                result.add_recommendation("Consider ONNX backend for reranker CPU performance")
        
        # Recommend OpenVINO for Intel hardware
        if platform.processor().lower().find('intel') != -1:
            result.add_recommendation("Intel CPU detected - OpenVINO backend may provide better performance")
        
        # Recommend PyTorch for GPU if CUDA is available
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            result.add_recommendation("GPU available - PyTorch backend with CUDA may provide best performance")
    
    def _recommend_hardware_optimizations(self, config: ModelConfiguration, result: ValidationResult):
        """Recommend hardware-specific optimizations."""
        
        # Memory optimization recommendations
        available_memory_mb = psutil.virtual_memory().available // (1024 * 1024)
        
        if available_memory_mb < 4000:  # Less than 4GB
            result.add_recommendation("Limited memory detected - consider using smaller models or closing other applications")
        
        # CPU optimization recommendations
        cpu_count = psutil.cpu_count(logical=True)
        if cpu_count >= 8:
            result.add_recommendation("Multi-core CPU detected - models should perform well with parallel processing")
        
        # GPU optimization recommendations
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            if gpu_count > 1:
                result.add_recommendation(f"Multiple GPUs detected ({gpu_count}) - consider model parallelization for large models")
    
    def _find_existing_vector_stores(self) -> List[VectorStoreInfo]:
        """Find and analyze existing vector stores."""
        
        stores = []
        
        for path in self.vector_store_paths:
            if path.exists() and path.is_dir():
                store_info = self._analyze_vector_store(path)
                if store_info:
                    stores.append(store_info)
        
        return stores
    
    def _analyze_vector_store(self, path: Path) -> Optional[VectorStoreInfo]:
        """Analyze a vector store to extract metadata."""
        
        try:
            store_info = VectorStoreInfo(path=path)
            
            # Look for ChromaDB sqlite file
            chroma_db_path = path / "chroma.sqlite3"
            if chroma_db_path.exists():
                store_info.metadata["type"] = "chromadb"
                
                # Try to extract dimension information from ChromaDB
                try:
                    conn = sqlite3.connect(str(chroma_db_path))
                    cursor = conn.cursor()
                    
                    # Get collection information
                    cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
                    tables = [row[0] for row in cursor.fetchall()]
                    
                    if "embeddings" in tables:
                        cursor.execute("SELECT COUNT(*) FROM embeddings")
                        count = cursor.fetchone()[0]
                        store_info.total_vectors = count
                        
                        # Try to get a sample embedding to determine dimensions
                        cursor.execute("SELECT embedding FROM embeddings LIMIT 1")
                        sample = cursor.fetchone()
                        if sample and sample[0]:
                            # ChromaDB stores embeddings as JSON arrays
                            try:
                                import json
                                embedding_data = json.loads(sample[0])
                                if isinstance(embedding_data, list):
                                    store_info.embedding_dimension = len(embedding_data)
                            except (json.JSONDecodeError, TypeError):
                                pass
                    
                    conn.close()
                    
                except Exception as e:
                    logger.warning(f"Could not analyze ChromaDB at {path}: {e}")
            
            return store_info
            
        except Exception as e:
            logger.warning(f"Could not analyze vector store at {path}: {e}")
            return None
    
    def _detect_hardware(self) -> HardwareType:
        """Detect the type of hardware available."""
        
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            # Check GPU vendor
            gpu_name = torch.cuda.get_device_name(0).lower()
            if "nvidia" in gpu_name or "geforce" in gpu_name or "quadro" in gpu_name:
                return HardwareType.GPU_NVIDIA
            elif "amd" in gpu_name or "radeon" in gpu_name:
                return HardwareType.GPU_AMD
            elif "intel" in gpu_name:
                return HardwareType.GPU_INTEL
            else:
                return HardwareType.MIXED
        else:
            return HardwareType.CPU_ONLY
    
    def _initialize_compatibility_matrix(self) -> CompatibilityMatrix:
        """Initialize the compatibility matrix with known model combinations."""
        
        # Get all available models
        embedding_models = list(self.model_registry.get_models_by_type("embedding").keys())
        reranker_models = list(self.model_registry.get_models_by_type("reranker").keys())
        backends = ["pytorch", "onnx", "openvino"]
        
        matrix = CompatibilityMatrix(
            embedding_models=embedding_models,
            reranker_models=reranker_models,
            backends=backends
        )
        
        # Define recommended combinations
        matrix.recommended_combinations = [
            {
                "embedding": "all-MiniLM-L6-v2",
                "reranker": "cross-encoder/ms-marco-MiniLM-L6-v2",
                "backend": "pytorch",
                "description": "Fast and efficient combination for general use"
            },
            {
                "embedding": "all-mpnet-base-v2",
                "reranker": "cross-encoder/ms-marco-MiniLM-L12-v2",
                "backend": "pytorch",
                "description": "High-quality combination for accuracy-focused applications"
            },
            {
                "embedding": "all-MiniLM-L6-v2",
                "reranker": "cross-encoder/ms-marco-MiniLM-L6-v2",
                "backend": "onnx",
                "description": "Optimized combination for production CPU deployment"
            }
        ]
        
        # Define known issues (none currently, but framework is ready)
        matrix.known_issues = {
            # Example: "model1+model2": ["Issue description"]
        }
        
        return matrix
    
    def get_compatibility_matrix_documentation(self) -> str:
        """Generate documentation for the compatibility matrix."""
        
        doc = "# Model Compatibility Matrix\n\n"
        doc += "This document describes the compatibility between different model combinations.\n\n"
        
        doc += "## Supported Models\n\n"
        doc += "### Embedding Models\n"
        for model_name in self.compatibility_matrix.embedding_models:
            model_info = self.model_registry.get_model("embedding", model_name)
            if model_info:
                doc += f"- **{model_name}**: {model_info.dimensions}D, {model_info.memory_mb}MB, {model_info.speed.value}\n"
        
        doc += "\n### Reranker Models\n"
        for model_name in self.compatibility_matrix.reranker_models:
            model_info = self.model_registry.get_model("reranker", model_name)
            if model_info:
                doc += f"- **{model_name}**: {model_info.memory_mb}MB, {model_info.speed.value}\n"
        
        doc += "\n### Supported Backends\n"
        for backend in self.compatibility_matrix.backends:
            doc += f"- **{backend}**: "
            if backend == "pytorch":
                doc += "Default backend, best compatibility\n"
            elif backend == "onnx":
                doc += "Optimized for production, better CPU performance\n"
            elif backend == "openvino":
                doc += "Intel-optimized, best for Intel hardware\n"
        
        doc += "\n## Recommended Combinations\n\n"
        for combo in self.compatibility_matrix.recommended_combinations:
            doc += f"### {combo['embedding']} + {combo['reranker']} ({combo['backend']})\n"
            doc += f"{combo['description']}\n\n"
        
        doc += "## Hardware Compatibility\n\n"
        doc += "### CPU Requirements\n"
        doc += "- Minimum: 4 cores, 4GB RAM\n"
        doc += "- Recommended: 8+ cores, 8GB+ RAM\n"
        doc += "- Intel CPUs: Consider OpenVINO backend for optimization\n\n"
        
        doc += "### GPU Requirements\n"
        doc += "- NVIDIA GPUs: Full CUDA support with PyTorch\n"
        doc += "- Minimum VRAM: 2GB for small models, 4GB+ for large models\n"
        doc += "- Compute Capability: 6.0+ recommended\n\n"
        
        doc += "### Memory Requirements by Model Size\n"
        doc += "- Small models (384D): ~200MB total\n"
        doc += "- Medium models (768D): ~600MB total\n"
        doc += "- Large models (1024D+): ~1GB+ total\n\n"
        
        return doc


def create_compatibility_validator(model_registry: Optional[ModelRegistry] = None) -> ModelCompatibilityValidator:
    """
    Factory function to create a ModelCompatibilityValidator instance.
    
    Args:
        model_registry: Optional ModelRegistry instance
        
    Returns:
        Configured ModelCompatibilityValidator instance
    """
    return ModelCompatibilityValidator(model_registry)


if __name__ == "__main__":
    # Example usage and testing
    from model_config import ModelConfiguration, ModelBackend
    
    # Create validator
    validator = create_compatibility_validator()
    
    # Test configuration
    config = ModelConfiguration(
        embedding_model="all-MiniLM-L6-v2",
        reranker_model="cross-encoder/ms-marco-MiniLM-L6-v2",
        embedding_backend=ModelBackend.PYTORCH,
        reranker_backend=ModelBackend.PYTORCH
    )
    
    # Validate compatibility
    result = validator.validate_model_compatibility(config)
    
    # Print results
    print("Compatibility Validation Results:")
    print("=" * 50)
    print(result.get_summary())
    
    if result.compatibility_issues:
        print("\nCompatibility Issues:")
        for issue in result.compatibility_issues:
            print(f"- {issue}")
    
    if result.recommendations:
        print("\nRecommendations:")
        for rec in result.recommendations:
            print(f"- {rec}")
    
    # Generate compatibility matrix documentation
    print("\n" + "=" * 50)
    print("Compatibility Matrix Documentation:")
    print("=" * 50)
    print(validator.get_compatibility_matrix_documentation())