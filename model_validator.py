#!/usr/bin/env python3
"""
Model Validation and Warning System for Vintage Story RAG System

This module provides comprehensive model validation, performance warning generation,
and compatibility checking for embedding models, reranking models, and LM Studio models.
It includes model availability checking using sentence-transformers model loading,
performance impact assessment, and recommendation generation.

Addresses Requirements: 4.1, 4.2, 4.3, 4.4, 6.3
"""

import logging
import os
import asyncio
import psutil
import time
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
import requests
from sentence_transformers import SentenceTransformer, CrossEncoder
from sentence_transformers.util import http_get
import torch
import numpy as np
from dataclasses import dataclass

# Import our model configuration classes
from model_config import (
    ModelConfiguration, ModelInfo, ValidationResult, PerformanceProfile,
    ModelRegistry, ModelSize, ModelSpeed
)
from lm_studio_detector import LMStudioModelDetector
from model_compatibility_validator import ModelCompatibilityValidator

# Import enhanced error handling
try:
    from model_error_handler import (
        ModelConfigurationErrorHandler, ModelErrorType, ModelErrorContext,
        get_model_error_handler, with_model_error_handling
    )
    ENHANCED_ERROR_HANDLING = True
except ImportError:
    ENHANCED_ERROR_HANDLING = False
    logging.warning("Enhanced model error handling not available")

logger = logging.getLogger(__name__)


@dataclass
class ModelAvailabilityResult:
    """Result of model availability check."""
    is_available: bool
    load_time_ms: Optional[float] = None
    memory_usage_mb: Optional[int] = None
    error_message: Optional[str] = None
    fallback_suggestions: List[str] = None
    
    def __post_init__(self):
        if self.fallback_suggestions is None:
            self.fallback_suggestions = []


class ModelValidator:
    """
    Model validator class for configuration validation.
    
    This class provides comprehensive validation of model configurations including:
    - Model availability checking using sentence-transformers model loading
    - Performance warning generation based on model size and memory usage
    - Compatibility checking between embedding models and existing vector stores
    - Recommendation generation for optimal model configurations
    
    Addresses Requirements: 4.1, 4.2, 4.3, 4.4, 6.3
    """
    
    def __init__(self, model_registry: Optional[ModelRegistry] = None):
        """
        Initialize the model validator.
        
        Args:
            model_registry: Optional ModelRegistry instance. If None, creates a new one.
        """
        self.model_registry = model_registry or ModelRegistry()
        self.lm_studio_detector = LMStudioModelDetector()
        
        # Initialize compatibility validator
        self.compatibility_validator = ModelCompatibilityValidator(self.model_registry)
        
        # Enhanced error handling integration
        if ENHANCED_ERROR_HANDLING:
            self.error_handler = get_model_error_handler()
            logger.info("🔧 Enhanced error handling enabled for model validation")
        else:
            self.error_handler = None
        
        # Performance thresholds for warnings
        self.performance_thresholds = {
            'latency_warning_ms': 100.0,
            'latency_critical_ms': 500.0,
            'memory_warning_mb': 1000,
            'memory_critical_mb': 4000,
            'total_memory_warning_mb': 2000,
            'total_memory_critical_mb': 8000
        }
        
        # Cache for model availability results to avoid repeated loading
        self._availability_cache: Dict[str, ModelAvailabilityResult] = {}
        
        # System information
        self._system_memory_mb = psutil.virtual_memory().total // (1024 * 1024)
        self._available_memory_mb = psutil.virtual_memory().available // (1024 * 1024)
    
    def validate_configuration(self, config: ModelConfiguration) -> ValidationResult:
        """
        Validate a complete model configuration.
        
        This method performs comprehensive validation including model availability,
        performance impact assessment, compatibility checking, and generates
        recommendations for optimal configurations.
        
        Args:
            config: ModelConfiguration to validate
            
        Returns:
            ValidationResult with detailed validation information
            
        Addresses Requirements: 4.1, 4.2, 4.3, 4.4, 6.3
        """
        result = ValidationResult()
        
        try:
            # 1. Validate individual model availability
            self._validate_embedding_model(config, result)
            self._validate_reranker_model(config, result)
            self._validate_lm_studio_model(config, result)
            
            # 2. Check performance implications
            self._check_performance_warnings(config, result)
            
            # 3. Check compatibility issues
            self._validate_compatibility(config, result)
            
            # 4. Run comprehensive compatibility validation
            compatibility_result = self.compatibility_validator.validate_model_compatibility(config)
            self._merge_compatibility_results(result, compatibility_result)
            
            # 5. Generate recommendations
            self._generate_recommendations(config, result)
            
            # 5. Calculate overall performance profile
            performance_profile = self._calculate_performance_profile(config)
            result.estimated_total_memory_mb = performance_profile.estimated_memory_mb
            result.estimated_total_latency_ms = performance_profile.estimated_latency_ms
            result.performance_impact_level = performance_profile.performance_tier
            
            logger.info(f"Model configuration validation completed: {result.get_summary()}")
            
        except Exception as e:
            logger.error(f"Error during model configuration validation: {e}")
            result.add_error(f"Validation failed due to unexpected error: {str(e)}")
        
        return result
    
    def _validate_embedding_model(self, config: ModelConfiguration, result: ValidationResult):
        """Validate embedding model availability and characteristics."""
        model_name = config.embedding_model
        
        # Check if model is in registry
        model_info = self.model_registry.get_model("embedding", model_name)
        if not model_info:
            result.add_warning(f"Embedding model '{model_name}' not found in registry. Performance characteristics unknown.")
        
        # Check model availability
        availability = self._check_model_availability(
            model_name, "embedding", config.embedding_device, config.embedding_backend.value
        )
        
        result.validated_models[f"embedding:{model_name}"] = availability.is_available
        
        if not availability.is_available:
            result.add_error(f"Embedding model '{model_name}' is not available: {availability.error_message}")
            if availability.fallback_suggestions:
                result.add_recommendation(f"Consider using alternative embedding models: {', '.join(availability.fallback_suggestions)}")
        else:
            # Add performance information if available
            if availability.load_time_ms:
                if availability.load_time_ms > 5000:  # 5 seconds
                    result.add_performance_warning(f"Embedding model '{model_name}' has slow loading time: {availability.load_time_ms:.1f}ms")
            
            if availability.memory_usage_mb:
                if availability.memory_usage_mb > self.performance_thresholds['memory_warning_mb']:
                    result.add_resource_warning(f"Embedding model '{model_name}' uses significant memory: {availability.memory_usage_mb}MB")
    
    def _validate_reranker_model(self, config: ModelConfiguration, result: ValidationResult):
        """Validate reranker model availability and characteristics."""
        model_name = config.reranker_model
        
        # Check if model is in registry
        model_info = self.model_registry.get_model("reranker", model_name)
        if not model_info:
            result.add_warning(f"Reranker model '{model_name}' not found in registry. Performance characteristics unknown.")
        
        # Check model availability
        availability = self._check_model_availability(
            model_name, "reranker", config.reranker_device, config.reranker_backend.value
        )
        
        result.validated_models[f"reranker:{model_name}"] = availability.is_available
        
        if not availability.is_available:
            result.add_error(f"Reranker model '{model_name}' is not available: {availability.error_message}")
            if availability.fallback_suggestions:
                result.add_recommendation(f"Consider using alternative reranker models: {', '.join(availability.fallback_suggestions)}")
        else:
            # Add performance information if available
            if availability.load_time_ms:
                if availability.load_time_ms > 3000:  # 3 seconds
                    result.add_performance_warning(f"Reranker model '{model_name}' has slow loading time: {availability.load_time_ms:.1f}ms")
            
            if availability.memory_usage_mb:
                if availability.memory_usage_mb > self.performance_thresholds['memory_warning_mb']:
                    result.add_resource_warning(f"Reranker model '{model_name}' uses significant memory: {availability.memory_usage_mb}MB")
    
    def _validate_lm_studio_model(self, config: ModelConfiguration, result: ValidationResult):
        """Validate LM Studio model availability and connectivity."""
        try:
            # Update detector URL if different from config
            if self.lm_studio_detector.connection.url != config.lm_studio_url:
                self.lm_studio_detector.connection.url = config.lm_studio_url
            
            # Check LM Studio connectivity
            is_connected = asyncio.run(self.lm_studio_detector.test_connection())
            
            if not is_connected:
                result.add_error(f"Cannot connect to LM Studio at {config.lm_studio_url}")
                result.add_recommendation("Ensure LM Studio is running and accessible at the specified URL")
                result.validated_models[f"lm_studio:{config.lm_studio_model}"] = False
                return
            
            # Check if specific model is loaded
            available_models = asyncio.run(self.lm_studio_detector.get_available_models())
            
            model_found = False
            for model in available_models:
                if model.id.lower() == config.lm_studio_model.lower():
                    model_found = True
                    break
            
            result.validated_models[f"lm_studio:{config.lm_studio_model}"] = model_found
            
            if not model_found:
                result.add_warning(f"LM Studio model '{config.lm_studio_model}' is not currently loaded")
                if available_models:
                    available_model_names = [m.id for m in available_models]
                    result.add_recommendation(f"Available models in LM Studio: {', '.join(available_model_names)}")
                else:
                    result.add_recommendation("Load a model in LM Studio before using the system")
            
        except Exception as e:
            logger.error(f"Error validating LM Studio model: {e}")
            result.add_error(f"Failed to validate LM Studio model: {str(e)}")
            result.validated_models[f"lm_studio:{config.lm_studio_model}"] = False
    
    def _check_model_availability(self, model_name: str, model_type: str, 
                                device: Optional[str], backend: str) -> ModelAvailabilityResult:
        """
        Check if a model is available and can be loaded.
        
        Uses sentence-transformers model loading to verify availability.
        Caches results to avoid repeated loading of the same models.
        Enhanced with comprehensive error handling and recovery suggestions.
        """
        cache_key = f"{model_type}:{model_name}:{device}:{backend}"
        
        # Check cache first
        if cache_key in self._availability_cache:
            return self._availability_cache[cache_key]
        
        result = ModelAvailabilityResult(is_available=False)
        
        # Use enhanced error handling if available
        if self.error_handler and ENHANCED_ERROR_HANDLING:
            @self.error_handler.with_model_error_handling(
                operation="load_test",
                model_name=model_name,
                model_type=model_type,
                enable_fallback=False  # We handle fallbacks manually here
            )
            def load_and_test_model():
                return self._load_and_test_model_internal(model_name, model_type, device, backend)
            
            operation_result = load_and_test_model()
            
            if operation_result.success:
                result.is_available = True
                result.load_time_ms = operation_result.execution_time_ms
                result.memory_usage_mb = operation_result.memory_used_mb
            else:
                result.error_message = operation_result.error_context.error_message if operation_result.error_context else "Unknown error"
                result.fallback_suggestions = (
                    operation_result.error_context.suggested_alternatives 
                    if operation_result.error_context 
                    else self._get_fallback_suggestions(model_type, model_name)
                )
        else:
            # Fallback to original implementation
            try:
                start_time = time.time()
                initial_memory = psutil.Process().memory_info().rss // (1024 * 1024)
                
                # Try to load the model based on type
                if model_type == "embedding":
                    # Prepare kwargs for SentenceTransformer
                    kwargs = {}
                    if device:
                        kwargs['device'] = device
                    if backend and backend != "pytorch":
                        kwargs['backend'] = backend
                    
                    model = SentenceTransformer(model_name, **kwargs)
                    # Test encoding to ensure model works
                    test_embedding = model.encode("test sentence", show_progress_bar=False)
                    if test_embedding is not None and len(test_embedding) > 0:
                        result.is_available = True
                    
                elif model_type == "reranker":
                    # Prepare kwargs for CrossEncoder
                    kwargs = {}
                    if device:
                        kwargs['device'] = device
                    if backend and backend != "pytorch":
                        kwargs['backend'] = backend
                    
                    model = CrossEncoder(model_name, **kwargs)
                    # Test prediction to ensure model works
                    test_score = model.predict([("test query", "test document")])
                    if test_score is not None:
                        result.is_available = True
                
                # Calculate performance metrics
                end_time = time.time()
                final_memory = psutil.Process().memory_info().rss // (1024 * 1024)
                
                result.load_time_ms = (end_time - start_time) * 1000
                result.memory_usage_mb = max(0, final_memory - initial_memory)
                
                # Clean up model to free memory
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                
            except Exception as e:
                logger.warning(f"Failed to load {model_type} model '{model_name}': {e}")
                result.error_message = str(e)
                result.fallback_suggestions = self._get_fallback_suggestions(model_type, model_name)
        
        # Cache the result
        self._availability_cache[cache_key] = result
        return result
    
    def _load_and_test_model_internal(self, model_name: str, model_type: str, 
                                    device: Optional[str], backend: str) -> Any:
        """Internal method for loading and testing models with enhanced error handling."""
        start_time = time.time()
        initial_memory = psutil.Process().memory_info().rss // (1024 * 1024)
        
        # Try to load the model based on type
        if model_type == "embedding":
            # Prepare kwargs for SentenceTransformer
            kwargs = {}
            if device:
                kwargs['device'] = device
            if backend and backend != "pytorch":
                kwargs['backend'] = backend
            
            model = SentenceTransformer(model_name, **kwargs)
            # Test encoding to ensure model works
            test_embedding = model.encode("test sentence", show_progress_bar=False)
            if test_embedding is None or len(test_embedding) == 0:
                raise RuntimeError("Model loaded but failed to generate embeddings")
            
        elif model_type == "reranker":
            # Prepare kwargs for CrossEncoder
            kwargs = {}
            if device:
                kwargs['device'] = device
            if backend and backend != "pytorch":
                kwargs['backend'] = backend
            
            model = CrossEncoder(model_name, **kwargs)
            # Test prediction to ensure model works
            test_score = model.predict([("test query", "test document")])
            if test_score is None:
                raise RuntimeError("Model loaded but failed to generate reranking scores")
        
        # Clean up model to free memory
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        return True  # Success
    
    def _get_fallback_suggestions(self, model_type: str, failed_model: str) -> List[str]:
        """Get fallback model suggestions when a model fails to load."""
        suggestions = []
        
        if model_type == "embedding":
            # Suggest fastest and most reliable embedding models
            fast_models = self.model_registry.get_fastest_models("embedding", limit=3)
            suggestions.extend([model.name for model in fast_models])
            
        elif model_type == "reranker":
            # Suggest fastest and most reliable reranker models
            fast_models = self.model_registry.get_fastest_models("reranker", limit=3)
            suggestions.extend([model.name for model in fast_models])
        
        # Remove the failed model from suggestions
        suggestions = [s for s in suggestions if s != failed_model]
        
        return suggestions[:3]  # Limit to top 3 suggestions
    
    def _check_performance_warnings(self, config: ModelConfiguration, result: ValidationResult):
        """Generate performance warnings based on model characteristics and system resources."""
        
        # Get model information from registry
        embedding_info = self.model_registry.get_model("embedding", config.embedding_model)
        reranker_info = self.model_registry.get_model("reranker", config.reranker_model)
        
        total_memory_estimate = 0
        total_latency_estimate = 0
        
        # Check embedding model performance
        if embedding_info:
            total_memory_estimate += embedding_info.memory_mb
            if embedding_info.avg_latency_ms:
                total_latency_estimate += embedding_info.avg_latency_ms
            
            if embedding_info.size == ModelSize.LARGE:
                result.add_performance_warning(f"Large embedding model '{config.embedding_model}' may impact response times")
            
            if embedding_info.speed == ModelSpeed.SLOW:
                result.add_performance_warning(f"Slow embedding model '{config.embedding_model}' may exceed {config.performance_target_ms}ms target")
        
        # Check reranker model performance
        if reranker_info:
            total_memory_estimate += reranker_info.memory_mb
            if reranker_info.avg_latency_ms:
                total_latency_estimate += reranker_info.avg_latency_ms
            
            if reranker_info.size == ModelSize.LARGE:
                result.add_performance_warning(f"Large reranker model '{config.reranker_model}' may impact response times")
            
            if reranker_info.speed == ModelSpeed.SLOW:
                result.add_performance_warning(f"Slow reranker model '{config.reranker_model}' may exceed {config.performance_target_ms}ms target")
        
        # Check total performance impact
        if total_latency_estimate > config.performance_target_ms:
            result.add_performance_warning(
                f"Combined model latency ({total_latency_estimate:.1f}ms) may exceed target ({config.performance_target_ms}ms)"
            )
        
        # Check memory usage against system resources
        if total_memory_estimate > self.performance_thresholds['total_memory_warning_mb']:
            result.add_resource_warning(f"Combined model memory usage ({total_memory_estimate}MB) is significant")
        
        if total_memory_estimate > self._available_memory_mb * 0.5:
            result.add_resource_warning(
                f"Models may use over 50% of available system memory ({total_memory_estimate}MB / {self._available_memory_mb}MB available)"
            )
        
        # Check if memory limit is exceeded
        if total_memory_estimate > config.memory_limit_mb:
            result.add_error(
                f"Combined model memory usage ({total_memory_estimate}MB) exceeds configured limit ({config.memory_limit_mb}MB)"
            )
    
    def _validate_compatibility(self, config: ModelConfiguration, result: ValidationResult):
        """Check compatibility between models and existing vector stores."""
        
        # Check embedding model compatibility with existing vector stores
        self._check_vector_store_compatibility(config, result)
        
        # Check device compatibility
        self._check_device_compatibility(config, result)
        
        # Check backend compatibility
        self._check_backend_compatibility(config, result)
    
    def _check_vector_store_compatibility(self, config: ModelConfiguration, result: ValidationResult):
        """Check if embedding model is compatible with existing vector stores."""
        
        # Look for existing ChromaDB vector store
        vector_store_paths = [
            "chroma_vs_wiki",
            "test_chroma_vs_wiki",
            Path.cwd() / "chroma_vs_wiki",
            Path.cwd() / "test_chroma_vs_wiki"
        ]
        
        existing_vector_store = None
        for path in vector_store_paths:
            if Path(path).exists() and Path(path).is_dir():
                existing_vector_store = path
                break
        
        if existing_vector_store:
            # Get embedding model dimensions
            embedding_info = self.model_registry.get_model("embedding", config.embedding_model)
            
            if embedding_info and embedding_info.dimensions:
                # Check if dimensions match what might be expected
                # This is a heuristic check since we can't easily inspect ChromaDB dimensions
                if embedding_info.dimensions not in [384, 768, 1024]:
                    result.add_compatibility_issue(
                        f"Embedding model dimensions ({embedding_info.dimensions}) may not be compatible with existing vector store"
                    )
                    result.add_recommendation(
                        "Consider re-ingesting data if changing embedding models with different dimensions"
                    )
                else:
                    result.add_warning(
                        f"Existing vector store found. Ensure embedding model '{config.embedding_model}' "
                        f"matches the model used to create the vector store, or re-ingest data."
                    )
    
    def _check_device_compatibility(self, config: ModelConfiguration, result: ValidationResult):
        """Check if specified devices are available."""
        
        # Check CUDA availability if GPU is requested
        devices_to_check = [config.embedding_device, config.reranker_device]
        
        for device in devices_to_check:
            if device and "cuda" in device.lower():
                if not torch.cuda.is_available():
                    result.add_compatibility_issue(f"CUDA device '{device}' requested but CUDA is not available")
                    result.add_recommendation("Install CUDA drivers or use CPU device")
                elif torch.cuda.device_count() == 0:
                    result.add_compatibility_issue(f"CUDA device '{device}' requested but no CUDA devices found")
                    result.add_recommendation("Check CUDA installation or use CPU device")
    
    def _check_backend_compatibility(self, config: ModelConfiguration, result: ValidationResult):
        """Check if specified backends are available."""
        
        backends_to_check = [config.embedding_backend.value, config.reranker_backend.value]
        
        for backend in backends_to_check:
            if backend == "onnx":
                try:
                    import onnxruntime
                except ImportError:
                    result.add_compatibility_issue(f"ONNX backend requested but onnxruntime is not installed")
                    result.add_recommendation("Install onnxruntime: pip install onnxruntime")
            
            elif backend == "openvino":
                try:
                    import optimum.intel
                except ImportError:
                    result.add_compatibility_issue(f"OpenVINO backend requested but optimum[intel] is not installed")
                    result.add_recommendation("Install OpenVINO support: pip install optimum[intel]")
    
    def _generate_recommendations(self, config: ModelConfiguration, result: ValidationResult):
        """Generate recommendations for optimal model configurations."""
        
        # Recommend faster models if performance is a concern
        if result.performance_warnings:
            self._recommend_faster_models(config, result)
        
        # Recommend memory-efficient models if memory is a concern
        if result.resource_warnings:
            self._recommend_memory_efficient_models(config, result)
        
        # Recommend optimal configurations for current hardware
        self._recommend_hardware_optimal_configs(config, result)
    
    def _recommend_faster_models(self, config: ModelConfiguration, result: ValidationResult):
        """Recommend faster model alternatives."""
        
        # Get fastest embedding models
        fast_embedding_models = self.model_registry.get_fastest_models("embedding", limit=2)
        if fast_embedding_models and config.embedding_model not in [m.name for m in fast_embedding_models]:
            model_names = [m.name for m in fast_embedding_models]
            result.add_recommendation(f"For better performance, consider faster embedding models: {', '.join(model_names)}")
        
        # Get fastest reranker models
        fast_reranker_models = self.model_registry.get_fastest_models("reranker", limit=2)
        if fast_reranker_models and config.reranker_model not in [m.name for m in fast_reranker_models]:
            model_names = [m.name for m in fast_reranker_models]
            result.add_recommendation(f"For better performance, consider faster reranker models: {', '.join(model_names)}")
    
    def _recommend_memory_efficient_models(self, config: ModelConfiguration, result: ValidationResult):
        """Recommend memory-efficient model alternatives."""
        
        # Get smallest embedding models
        small_embedding_models = self.model_registry.get_smallest_models("embedding", limit=2)
        if small_embedding_models and config.embedding_model not in [m.name for m in small_embedding_models]:
            model_names = [m.name for m in small_embedding_models]
            result.add_recommendation(f"For lower memory usage, consider smaller embedding models: {', '.join(model_names)}")
        
        # Get smallest reranker models
        small_reranker_models = self.model_registry.get_smallest_models("reranker", limit=2)
        if small_reranker_models and config.reranker_model not in [m.name for m in small_reranker_models]:
            model_names = [m.name for m in small_reranker_models]
            result.add_recommendation(f"For lower memory usage, consider smaller reranker models: {', '.join(model_names)}")
    
    def _recommend_hardware_optimal_configs(self, config: ModelConfiguration, result: ValidationResult):
        """Recommend optimal configurations based on current hardware."""
        
        # Check if GPU is available and recommend GPU usage
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            if not config.embedding_device or "cpu" in config.embedding_device.lower():
                result.add_recommendation("GPU detected. Consider using 'cuda' device for embedding model for better performance")
            
            if not config.reranker_device or "cpu" in config.reranker_device.lower():
                result.add_recommendation("GPU detected. Consider using 'cuda' device for reranker model for better performance")
    
    def _merge_compatibility_results(self, main_result: ValidationResult, compatibility_result: ValidationResult):
        """
        Merge compatibility validation results into the main validation result.
        
        Args:
            main_result: Main validation result to merge into
            compatibility_result: Compatibility validation result to merge from
        """
        # Merge compatibility issues
        main_result.compatibility_issues.extend(compatibility_result.compatibility_issues)
        
        # Merge recommendations (avoid duplicates)
        for rec in compatibility_result.recommendations:
            if rec not in main_result.recommendations:
                main_result.recommendations.append(rec)
        
        # Merge warnings (avoid duplicates)
        for warning in compatibility_result.warnings:
            if warning not in main_result.warnings:
                main_result.warnings.append(warning)
        
        # Merge performance warnings (avoid duplicates)
        for perf_warning in compatibility_result.performance_warnings:
            if perf_warning not in main_result.performance_warnings:
                main_result.performance_warnings.append(perf_warning)
        
        # Merge resource warnings (avoid duplicates)
        for resource_warning in compatibility_result.resource_warnings:
            if resource_warning not in main_result.resource_warnings:
                main_result.resource_warnings.append(resource_warning)
        
        # Merge errors (avoid duplicates)
        for error in compatibility_result.errors:
            if error not in main_result.errors:
                main_result.errors.append(error)
                main_result.is_valid = False
        
        # Update validation status if compatibility validation failed
        if not compatibility_result.is_valid:
            main_result.is_valid = False
        
        logger.debug(f"Merged compatibility validation results: {len(compatibility_result.compatibility_issues)} issues, "
                    f"{len(compatibility_result.recommendations)} recommendations")
        
        # Recommend ONNX backend for production deployments
        if config.embedding_backend.value == "pytorch":
            result.add_recommendation("Consider using 'onnx' backend for embedding model for optimized inference")
        
        if config.reranker_backend.value == "pytorch":
            result.add_recommendation("Consider using 'onnx' backend for reranker model for optimized inference")
        
        # Memory-based recommendations
        if self._available_memory_mb < 4000:  # Less than 4GB available
            result.add_recommendation("Limited memory detected. Consider using smaller models or reducing batch sizes")
        elif self._available_memory_mb > 16000:  # More than 16GB available
            result.add_recommendation("Ample memory available. You can safely use larger, higher-quality models")
    
    def _calculate_performance_profile(self, config: ModelConfiguration) -> PerformanceProfile:
        """Calculate estimated performance profile for the configuration."""
        
        embedding_info = self.model_registry.get_model("embedding", config.embedding_model)
        reranker_info = self.model_registry.get_model("reranker", config.reranker_model)
        
        # Estimate total latency
        total_latency = 0
        if embedding_info and embedding_info.avg_latency_ms:
            total_latency += embedding_info.avg_latency_ms
        else:
            total_latency += 50  # Default estimate
        
        if reranker_info and reranker_info.avg_latency_ms:
            total_latency += reranker_info.avg_latency_ms
        else:
            total_latency += 20  # Default estimate
        
        # Add LM Studio latency estimate (typically much higher)
        total_latency += 800  # Default LM Studio estimate
        
        # Estimate total memory
        total_memory = 0
        if embedding_info:
            total_memory += embedding_info.memory_mb
        else:
            total_memory += 200  # Default estimate
        
        if reranker_info:
            total_memory += reranker_info.memory_mb
        else:
            total_memory += 100  # Default estimate
        
        # LM Studio memory is handled separately (not loaded in this process)
        
        # Calculate quality and efficiency scores
        quality_score = 0.7  # Default
        if embedding_info and reranker_info:
            # Higher quality for larger models, but with diminishing returns
            size_quality_map = {ModelSize.SMALL: 0.6, ModelSize.MEDIUM: 0.8, ModelSize.LARGE: 0.9}
            embedding_quality = size_quality_map.get(embedding_info.size, 0.7)
            reranker_quality = size_quality_map.get(reranker_info.size, 0.7)
            quality_score = (embedding_quality + reranker_quality) / 2
        
        # Efficiency score based on performance per resource unit
        efficiency_score = min(1.0, (1000 / total_latency) * (2000 / total_memory))
        
        # Overall score combines quality and efficiency
        overall_score = (quality_score * 0.6) + (efficiency_score * 0.4)
        
        # Check if meets target latency
        meets_target = total_latency <= config.performance_target_ms
        
        # Check if within memory limit
        within_memory_limit = total_memory <= config.memory_limit_mb
        
        return PerformanceProfile(
            estimated_latency_ms=total_latency,
            estimated_memory_mb=total_memory,
            quality_score=quality_score,
            efficiency_score=efficiency_score,
            overall_score=overall_score,
            meets_target_latency=meets_target,
            within_memory_limit=within_memory_limit,
            embedding_latency_ms=embedding_info.avg_latency_ms if embedding_info else None,
            reranking_latency_ms=reranker_info.avg_latency_ms if reranker_info else None,
            generation_latency_ms=800.0,  # LM Studio estimate
            embedding_memory_mb=embedding_info.memory_mb if embedding_info else None,
            reranking_memory_mb=reranker_info.memory_mb if reranker_info else None,
            generation_memory_mb=2500  # LM Studio estimate (separate process)
        )
    
    def clear_cache(self):
        """Clear the model availability cache."""
        self._availability_cache.clear()
        logger.info("Model availability cache cleared")
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get statistics about the model availability cache."""
        return {
            'cache_size': len(self._availability_cache),
            'cached_models': list(self._availability_cache.keys()),
            'system_memory_mb': self._system_memory_mb,
            'available_memory_mb': self._available_memory_mb
        }


# Convenience functions for common validation tasks

def validate_model_configuration(config: ModelConfiguration) -> ValidationResult:
    """
    Convenience function to validate a model configuration.
    
    Args:
        config: ModelConfiguration to validate
        
    Returns:
        ValidationResult with validation details
    """
    validator = ModelValidator()
    return validator.validate_configuration(config)


def check_model_availability(model_name: str, model_type: str, 
                           device: Optional[str] = None, 
                           backend: str = "pytorch") -> ModelAvailabilityResult:
    """
    Convenience function to check if a specific model is available.
    
    Args:
        model_name: Name of the model to check
        model_type: Type of model ("embedding", "reranker")
        device: Device to use (optional)
        backend: Backend to use (default: "pytorch")
        
    Returns:
        ModelAvailabilityResult with availability information
    """
    validator = ModelValidator()
    return validator._check_model_availability(model_name, model_type, device, backend)


if __name__ == "__main__":
    # Example usage and testing
    logging.basicConfig(level=logging.INFO)
    
    # Test with default configuration
    config = ModelConfiguration()
    validator = ModelValidator()
    
    print("Testing model validation with default configuration...")
    result = validator.validate_configuration(config)
    
    print(f"\nValidation Result: {result.get_summary()}")
    
    if result.errors:
        print("\nErrors:")
        for error in result.errors:
            print(f"  ❌ {error}")
    
    if result.warnings:
        print("\nWarnings:")
        for warning in result.warnings:
            print(f"  ⚠️ {warning}")
    
    if result.performance_warnings:
        print("\nPerformance Warnings:")
        for warning in result.performance_warnings:
            print(f"  🐌 {warning}")
    
    if result.recommendations:
        print("\nRecommendations:")
        for rec in result.recommendations:
            print(f"  💡 {rec}")
    
    print(f"\nEstimated Performance:")
    print(f"  Memory: {result.estimated_total_memory_mb}MB")
    print(f"  Latency: {result.estimated_total_latency_ms:.1f}ms")
    print(f"  Impact Level: {result.performance_impact_level}")