#!/usr/bin/env python3
"""
Model Configuration Error Handling and Logging System

This module provides comprehensive error handling and logging specifically for model
configuration operations in the Vintage Story RAG system. It extends the existing
error handling with model-specific error recovery strategies, detailed error messages
with actionable recommendations, and structured logging for all model operations.

Addresses Requirements: 1.3, 2.3, 3.3, 6.1, 6.2, 6.3
"""

import os
import sys
import time
import asyncio
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Any, Union, Callable, Tuple
from dataclasses import dataclass, field
from enum import Enum
from contextlib import contextmanager
import functools

from loguru import logger
import psutil
import requests
from sentence_transformers import SentenceTransformer, CrossEncoder
import torch

# Import model configuration classes
from model_config import (
    ModelConfiguration, ModelInfo, ValidationResult, PerformanceProfile,
    ModelRegistry, ModelSize, ModelSpeed, ModelBackend
)
from lm_studio_detector import LMStudioModelDetector, ModelStatus
from error_handling import VintageStoryErrorHandler, ErrorSeverity


class ModelErrorType(Enum):
    """Specific error types for model configuration operations."""
    MODEL_NOT_FOUND = "model_not_found"
    MODEL_LOAD_FAILED = "model_load_failed"
    MODEL_INCOMPATIBLE = "model_incompatible"
    DEVICE_UNAVAILABLE = "device_unavailable"
    BACKEND_UNSUPPORTED = "backend_unsupported"
    MEMORY_INSUFFICIENT = "memory_insufficient"
    PERFORMANCE_DEGRADED = "performance_degraded"
    LM_STUDIO_UNREACHABLE = "lm_studio_unreachable"
    LM_STUDIO_MODEL_UNLOADED = "lm_studio_model_unloaded"
    CONFIGURATION_INVALID = "configuration_invalid"
    VECTOR_STORE_MISMATCH = "vector_store_mismatch"


@dataclass
class ModelErrorContext:
    """Context information for model-related errors."""
    error_type: ModelErrorType
    model_name: str
    model_type: str  # "embedding", "reranker", "generation"
    operation: str  # "load", "validate", "configure", etc.
    
    # Error details
    error_message: str
    original_exception: Optional[Exception] = None
    
    # Context information
    device: Optional[str] = None
    backend: Optional[str] = None
    memory_usage_mb: Optional[int] = None
    load_time_ms: Optional[float] = None
    
    # Recovery information
    suggested_alternatives: List[str] = field(default_factory=list)
    recovery_actions: List[str] = field(default_factory=list)
    troubleshooting_steps: List[str] = field(default_factory=list)


@dataclass
class ModelOperationResult:
    """Result of a model operation with detailed error information."""
    success: bool
    operation: str
    model_name: str
    model_type: str
    
    # Success information
    result_data: Optional[Any] = None
    execution_time_ms: Optional[float] = None
    memory_used_mb: Optional[int] = None
    
    # Error information
    error_context: Optional[ModelErrorContext] = None
    warnings: List[str] = field(default_factory=list)
    
    # Recovery information
    fallback_used: bool = False
    fallback_model: Optional[str] = None


class ModelConfigurationErrorHandler:
    """
    Specialized error handler for model configuration operations.
    
    This class provides comprehensive error handling specifically for model configuration
    tasks including model loading, validation, and runtime switching. It extends the
    base error handling with model-specific recovery strategies and detailed diagnostics.
    
    Addresses Requirements: 1.3, 2.3, 3.3, 6.1, 6.2, 6.3
    """
    
    def __init__(
        self,
        base_error_handler: Optional[VintageStoryErrorHandler] = None,
        model_registry: Optional[ModelRegistry] = None,
        enable_fallback_recovery: bool = True,
        max_retry_attempts: int = 3
    ):
        """
        Initialize the model configuration error handler.
        
        Args:
            base_error_handler: Base error handler instance
            model_registry: Model registry for fallback suggestions
            enable_fallback_recovery: Whether to enable automatic fallback recovery
            max_retry_attempts: Maximum number of retry attempts for operations
        """
        # Use existing error handler or create new one
        if base_error_handler:
            self.base_handler = base_error_handler
        else:
            from error_handling import get_error_handler
            self.base_handler = get_error_handler()
        
        self.model_registry = model_registry or ModelRegistry()
        self.enable_fallback_recovery = enable_fallback_recovery
        self.max_retry_attempts = max_retry_attempts
        
        # LM Studio detector for generation model errors
        self.lm_studio_detector = LMStudioModelDetector()
        
        # Error tracking
        self._error_history: List[ModelErrorContext] = []
        self._operation_stats: Dict[str, Dict[str, int]] = {
            "load": {"success": 0, "failure": 0, "fallback": 0},
            "validate": {"success": 0, "failure": 0, "fallback": 0},
            "configure": {"success": 0, "failure": 0, "fallback": 0},
            "switch": {"success": 0, "failure": 0, "fallback": 0}
        }
        
        # Model-specific error patterns and solutions
        self._error_patterns = self._initialize_error_patterns()
        
        logger.info("🔧 Model Configuration Error Handler initialized")
        logger.info(f"📊 Fallback recovery: {'enabled' if enable_fallback_recovery else 'disabled'}")
        logger.info(f"🔄 Max retry attempts: {max_retry_attempts}")
    
    def _initialize_error_patterns(self) -> Dict[str, Dict[str, Any]]:
        """Initialize common error patterns and their solutions."""
        return {
            "model_not_found": {
                "patterns": [
                    "No such file or directory",
                    "Repository not found",
                    "Model not found",
                    "404 Client Error"
                ],
                "solutions": [
                    "Verify the model name is correct",
                    "Check if the model is available on Hugging Face",
                    "Try downloading the model manually first",
                    "Use a fallback model from the registry"
                ]
            },
            "memory_error": {
                "patterns": [
                    "CUDA out of memory",
                    "RuntimeError: out of memory",
                    "MemoryError",
                    "Cannot allocate memory"
                ],
                "solutions": [
                    "Switch to a smaller model",
                    "Use CPU instead of GPU",
                    "Reduce batch size",
                    "Clear GPU cache with torch.cuda.empty_cache()"
                ]
            },
            "device_error": {
                "patterns": [
                    "CUDA driver version is insufficient",
                    "No CUDA-capable device",
                    "device not found",
                    "Invalid device"
                ],
                "solutions": [
                    "Update CUDA drivers",
                    "Use CPU device instead",
                    "Check GPU availability with torch.cuda.is_available()",
                    "Verify device index is valid"
                ]
            },
            "backend_error": {
                "patterns": [
                    "No module named 'onnxruntime'",
                    "No module named 'optimum'",
                    "Backend not supported",
                    "ONNX model not found"
                ],
                "solutions": [
                    "Install required backend: pip install onnxruntime",
                    "Install optimum for OpenVINO: pip install optimum[intel]",
                    "Use PyTorch backend as fallback",
                    "Check if model supports the requested backend"
                ]
            },
            "lm_studio_error": {
                "patterns": [
                    "Connection refused",
                    "Connection timeout",
                    "HTTP 503",
                    "Model not loaded"
                ],
                "solutions": [
                    "Start LM Studio application",
                    "Load a model in LM Studio",
                    "Check LM Studio is running on correct port",
                    "Verify firewall settings"
                ]
            }
        }
    
    def with_model_error_handling(
        self,
        operation: str,
        model_name: str,
        model_type: str,
        enable_fallback: bool = True,
        fallback_models: Optional[List[str]] = None
    ):
        """
        Decorator for comprehensive model operation error handling.
        
        Args:
            operation: Name of the operation (load, validate, configure, etc.)
            model_name: Name of the model being operated on
            model_type: Type of model (embedding, reranker, generation)
            enable_fallback: Whether to enable fallback recovery
            fallback_models: Specific fallback models to try
        """
        def decorator(func: Callable) -> Callable:
            @functools.wraps(func)
            def wrapper(*args, **kwargs) -> ModelOperationResult:
                start_time = time.time()
                initial_memory = psutil.Process().memory_info().rss // (1024 * 1024)
                
                # Track operation attempt
                logger.info(f"🔄 Starting {operation} operation for {model_type} model '{model_name}'")
                
                # Try main operation
                try:
                    result = func(*args, **kwargs)
                    
                    # Calculate performance metrics
                    end_time = time.time()
                    final_memory = psutil.Process().memory_info().rss // (1024 * 1024)
                    execution_time = (end_time - start_time) * 1000
                    memory_used = max(0, final_memory - initial_memory)
                    
                    # Log success
                    logger.success(f"✅ {operation} completed for '{model_name}' in {execution_time:.1f}ms")
                    
                    # Track success
                    self._operation_stats[operation]["success"] += 1
                    
                    return ModelOperationResult(
                        success=True,
                        operation=operation,
                        model_name=model_name,
                        model_type=model_type,
                        result_data=result,
                        execution_time_ms=execution_time,
                        memory_used_mb=memory_used
                    )
                
                except Exception as e:
                    # Calculate performance metrics for failed operation
                    end_time = time.time()
                    execution_time = (end_time - start_time) * 1000
                    
                    # Create error context
                    error_context = self._create_error_context(
                        e, operation, model_name, model_type, kwargs
                    )
                    
                    # Log detailed error
                    self._log_model_error(error_context, execution_time)
                    
                    # Track error
                    self._error_history.append(error_context)
                    self._operation_stats[operation]["failure"] += 1
                    
                    # Try fallback recovery if enabled
                    if enable_fallback and self.enable_fallback_recovery:
                        fallback_result = self._attempt_fallback_recovery(
                            error_context, func, args, kwargs, fallback_models
                        )
                        if fallback_result:
                            self._operation_stats[operation]["fallback"] += 1
                            return fallback_result
                    
                    # Return failed result
                    return ModelOperationResult(
                        success=False,
                        operation=operation,
                        model_name=model_name,
                        model_type=model_type,
                        error_context=error_context,
                        execution_time_ms=execution_time
                    )
            
            return wrapper
        return decorator
    
    def _create_error_context(
        self,
        exception: Exception,
        operation: str,
        model_name: str,
        model_type: str,
        operation_kwargs: Dict[str, Any]
    ) -> ModelErrorContext:
        """Create detailed error context from exception."""
        
        error_message = str(exception)
        error_type = self._classify_error(exception, error_message)
        
        # Extract context information
        device = operation_kwargs.get("device")
        backend = operation_kwargs.get("backend")
        
        # Get suggested alternatives
        alternatives = self._get_model_alternatives(model_name, model_type, error_type)
        
        # Get recovery actions
        recovery_actions = self._get_recovery_actions(error_type, exception)
        
        # Get troubleshooting steps
        troubleshooting_steps = self._get_troubleshooting_steps(error_type, model_type)
        
        return ModelErrorContext(
            error_type=error_type,
            model_name=model_name,
            model_type=model_type,
            operation=operation,
            error_message=error_message,
            original_exception=exception,
            device=device,
            backend=backend,
            suggested_alternatives=alternatives,
            recovery_actions=recovery_actions,
            troubleshooting_steps=troubleshooting_steps
        )
    
    def _classify_error(self, exception: Exception, error_message: str) -> ModelErrorType:
        """Classify the type of error based on exception and message."""
        
        error_message_lower = error_message.lower()
        
        # Check for specific error patterns
        for error_category, pattern_info in self._error_patterns.items():
            for pattern in pattern_info["patterns"]:
                if pattern.lower() in error_message_lower:
                    if error_category == "model_not_found":
                        return ModelErrorType.MODEL_NOT_FOUND
                    elif error_category == "memory_error":
                        return ModelErrorType.MEMORY_INSUFFICIENT
                    elif error_category == "device_error":
                        return ModelErrorType.DEVICE_UNAVAILABLE
                    elif error_category == "backend_error":
                        return ModelErrorType.BACKEND_UNSUPPORTED
                    elif error_category == "lm_studio_error":
                        return ModelErrorType.LM_STUDIO_UNREACHABLE
        
        # Check exception types
        if isinstance(exception, FileNotFoundError):
            return ModelErrorType.MODEL_NOT_FOUND
        elif isinstance(exception, MemoryError) or "memory" in error_message_lower:
            return ModelErrorType.MEMORY_INSUFFICIENT
        elif isinstance(exception, RuntimeError) and "cuda" in error_message_lower:
            return ModelErrorType.DEVICE_UNAVAILABLE
        elif isinstance(exception, ImportError):
            return ModelErrorType.BACKEND_UNSUPPORTED
        elif isinstance(exception, (requests.ConnectionError, requests.Timeout)):
            return ModelErrorType.LM_STUDIO_UNREACHABLE
        elif isinstance(exception, ValueError):
            return ModelErrorType.CONFIGURATION_INVALID
        else:
            return ModelErrorType.MODEL_LOAD_FAILED
    
    def _get_model_alternatives(
        self, 
        failed_model: str, 
        model_type: str, 
        error_type: ModelErrorType
    ) -> List[str]:
        """Get alternative models based on the error type."""
        
        alternatives = []
        
        if error_type == ModelErrorType.MEMORY_INSUFFICIENT:
            # Suggest smaller models
            small_models = self.model_registry.get_models_by_size(ModelSize.SMALL, model_type)
            alternatives.extend([name for name in small_models.keys() if name != failed_model])
        
        elif error_type == ModelErrorType.PERFORMANCE_DEGRADED:
            # Suggest faster models
            fast_models = self.model_registry.get_fastest_models(model_type, limit=3)
            alternatives.extend([model.name for model in fast_models if model.name != failed_model])
        
        elif error_type in [ModelErrorType.MODEL_NOT_FOUND, ModelErrorType.MODEL_LOAD_FAILED]:
            # Suggest popular/reliable models
            if model_type == "embedding":
                alternatives.extend([
                    "all-MiniLM-L6-v2",
                    "all-mpnet-base-v2",
                    "all-distilroberta-v1"
                ])
            elif model_type == "reranker":
                alternatives.extend([
                    "cross-encoder/ms-marco-MiniLM-L6-v2",
                    "cross-encoder/ms-marco-MiniLM-L12-v2"
                ])
        
        # Remove the failed model from alternatives
        alternatives = [alt for alt in alternatives if alt != failed_model]
        
        return alternatives[:3]  # Limit to top 3 alternatives
    
    def _get_recovery_actions(
        self, 
        error_type: ModelErrorType, 
        exception: Exception
    ) -> List[str]:
        """Get specific recovery actions for the error type."""
        
        actions = []
        
        if error_type == ModelErrorType.MODEL_NOT_FOUND:
            actions.extend([
                "Verify model name spelling and availability",
                "Check internet connection for model download",
                "Try downloading the model manually first",
                "Use a different model from the registry"
            ])
        
        elif error_type == ModelErrorType.MEMORY_INSUFFICIENT:
            actions.extend([
                "Switch to a smaller model variant",
                "Use CPU instead of GPU if currently using GPU",
                "Close other applications to free memory",
                "Restart the application to clear memory leaks"
            ])
        
        elif error_type == ModelErrorType.DEVICE_UNAVAILABLE:
            actions.extend([
                "Check if CUDA is properly installed",
                "Verify GPU drivers are up to date",
                "Use 'cpu' device as fallback",
                "Check available devices with torch.cuda.device_count()"
            ])
        
        elif error_type == ModelErrorType.BACKEND_UNSUPPORTED:
            actions.extend([
                "Install required backend dependencies",
                "Use 'pytorch' backend as fallback",
                "Check model compatibility with backend",
                "Update backend libraries to latest version"
            ])
        
        elif error_type == ModelErrorType.LM_STUDIO_UNREACHABLE:
            actions.extend([
                "Start LM Studio application",
                "Check LM Studio is running on correct port",
                "Load a model in LM Studio interface",
                "Verify firewall is not blocking connection"
            ])
        
        elif error_type == ModelErrorType.CONFIGURATION_INVALID:
            actions.extend([
                "Check configuration parameter values",
                "Verify model supports specified settings",
                "Reset to default configuration",
                "Validate configuration against schema"
            ])
        
        return actions
    
    def _get_troubleshooting_steps(
        self, 
        error_type: ModelErrorType, 
        model_type: str
    ) -> List[str]:
        """Get detailed troubleshooting steps for the error."""
        
        steps = []
        
        # Common troubleshooting steps
        steps.extend([
            "Check system resources (memory, disk space)",
            "Verify internet connection for model downloads",
            "Review application logs for additional details"
        ])
        
        # Error-specific steps
        if error_type == ModelErrorType.MODEL_NOT_FOUND:
            steps.extend([
                "Search for the model on Hugging Face Hub",
                "Check if model name includes organization prefix",
                "Verify model is publicly available",
                "Try using model ID instead of name"
            ])
        
        elif error_type == ModelErrorType.MEMORY_INSUFFICIENT:
            steps.extend([
                "Monitor memory usage with task manager",
                "Check available system RAM",
                "Look for memory leaks in application",
                "Consider using model quantization"
            ])
        
        elif error_type == ModelErrorType.DEVICE_UNAVAILABLE:
            steps.extend([
                "Run nvidia-smi to check GPU status",
                "Verify CUDA version compatibility",
                "Check PyTorch CUDA installation",
                "Test with torch.cuda.is_available()"
            ])
        
        elif error_type == ModelErrorType.LM_STUDIO_UNREACHABLE:
            steps.extend([
                "Check LM Studio server logs",
                "Test connection with curl or browser",
                "Verify port is not in use by other applications",
                "Check network configuration and proxies"
            ])
        
        # Model-type specific steps
        if model_type == "embedding":
            steps.extend([
                "Test with sentence-transformers directly",
                "Check model dimensions compatibility",
                "Verify embedding model format"
            ])
        elif model_type == "reranker":
            steps.extend([
                "Test with cross-encoder directly",
                "Check reranker model input format",
                "Verify model supports query-document pairs"
            ])
        elif model_type == "generation":
            steps.extend([
                "Check LM Studio model loading status",
                "Verify model supports chat completion API",
                "Test with simple completion request"
            ])
        
        return steps
    
    def _log_model_error(
        self, 
        error_context: ModelErrorContext, 
        execution_time_ms: float
    ):
        """Log detailed model error with structured information."""
        
        # Main error message
        logger.error(
            f"❌ {error_context.operation} failed for {error_context.model_type} "
            f"model '{error_context.model_name}' after {execution_time_ms:.1f}ms"
        )
        
        # Error details
        logger.error(f"🔍 Error Type: {error_context.error_type.value}")
        logger.error(f"💬 Error Message: {error_context.error_message}")
        
        # Context information
        if error_context.device:
            logger.error(f"🖥️ Device: {error_context.device}")
        if error_context.backend:
            logger.error(f"⚙️ Backend: {error_context.backend}")
        
        # Log full traceback for debugging
        if error_context.original_exception:
            logger.opt(exception=error_context.original_exception).debug(
                f"Full traceback for {error_context.operation} operation"
            )
        
        # Suggestions
        if error_context.suggested_alternatives:
            logger.warning(f"🔄 Alternative models: {', '.join(error_context.suggested_alternatives[:3])}")
        
        if error_context.recovery_actions:
            logger.info("🛠️ Recovery actions:")
            for i, action in enumerate(error_context.recovery_actions[:3], 1):
                logger.info(f"   {i}. {action}")
        
        # Add to structured log for analysis
        logger.bind(
            error_type=error_context.error_type.value,
            model_name=error_context.model_name,
            model_type=error_context.model_type,
            operation=error_context.operation,
            execution_time_ms=execution_time_ms,
            device=error_context.device,
            backend=error_context.backend,
            alternatives=error_context.suggested_alternatives,
            recovery_actions=error_context.recovery_actions
        ).error("Model operation failed with detailed context")
    
    def _attempt_fallback_recovery(
        self,
        error_context: ModelErrorContext,
        original_func: Callable,
        args: tuple,
        kwargs: dict,
        fallback_models: Optional[List[str]] = None
    ) -> Optional[ModelOperationResult]:
        """Attempt to recover from error using fallback models."""
        
        if not self.enable_fallback_recovery:
            return None
        
        # Get fallback models
        if fallback_models:
            candidates = fallback_models
        else:
            candidates = error_context.suggested_alternatives
        
        if not candidates:
            logger.warning(f"⚠️ No fallback models available for '{error_context.model_name}'")
            return None
        
        logger.info(f"🔄 Attempting fallback recovery with {len(candidates)} alternatives")
        
        # Try each fallback model
        for fallback_model in candidates:
            try:
                logger.info(f"🔄 Trying fallback model: '{fallback_model}'")
                
                # Update kwargs with fallback model
                fallback_kwargs = kwargs.copy()
                # The specific parameter name depends on the function signature
                # This is a simplified approach - in practice, you'd need to inspect the function
                if 'model_name' in fallback_kwargs:
                    fallback_kwargs['model_name'] = fallback_model
                
                start_time = time.time()
                result = original_func(*args, **fallback_kwargs)
                end_time = time.time()
                
                execution_time = (end_time - start_time) * 1000
                
                logger.success(
                    f"✅ Fallback recovery successful with '{fallback_model}' "
                    f"in {execution_time:.1f}ms"
                )
                
                return ModelOperationResult(
                    success=True,
                    operation=error_context.operation,
                    model_name=fallback_model,
                    model_type=error_context.model_type,
                    result_data=result,
                    execution_time_ms=execution_time,
                    fallback_used=True,
                    fallback_model=fallback_model,
                    warnings=[f"Original model '{error_context.model_name}' failed, using fallback"]
                )
            
            except Exception as fallback_error:
                logger.warning(f"⚠️ Fallback model '{fallback_model}' also failed: {fallback_error}")
                continue
        
        logger.error(f"❌ All fallback attempts failed for '{error_context.model_name}'")
        return None
    
    async def validate_lm_studio_with_recovery(
        self, 
        model_name: str, 
        base_url: str = "http://localhost:1234/v1"
    ) -> ModelOperationResult:
        """
        Validate LM Studio model with comprehensive error handling and recovery.
        
        Args:
            model_name: Name of the model to validate
            base_url: LM Studio API base URL
            
        Returns:
            ModelOperationResult with validation details
        """
        start_time = time.time()
        
        try:
            # Update detector URL
            self.lm_studio_detector.connection.url = base_url
            
            # Test connection first
            logger.info(f"🔍 Testing LM Studio connection at {base_url}")
            is_connected = await self.lm_studio_detector.test_connection()
            
            if not is_connected:
                error_context = ModelErrorContext(
                    error_type=ModelErrorType.LM_STUDIO_UNREACHABLE,
                    model_name=model_name,
                    model_type="generation",
                    operation="validate",
                    error_message=f"Cannot connect to LM Studio at {base_url}",
                    recovery_actions=[
                        "Start LM Studio application",
                        "Check if LM Studio is running on the correct port",
                        "Verify firewall settings",
                        "Test connection manually with browser"
                    ],
                    troubleshooting_steps=[
                        "Check LM Studio server logs",
                        "Verify port 1234 is not in use by other applications",
                        "Test with curl: curl http://localhost:1234/v1/models",
                        "Check network configuration and proxies"
                    ]
                )
                
                execution_time = (time.time() - start_time) * 1000
                self._log_model_error(error_context, execution_time)
                
                return ModelOperationResult(
                    success=False,
                    operation="validate",
                    model_name=model_name,
                    model_type="generation",
                    error_context=error_context,
                    execution_time_ms=execution_time
                )
            
            # Check if specific model is available
            logger.info(f"🔍 Checking if model '{model_name}' is loaded in LM Studio")
            available_models = await self.lm_studio_detector.get_available_models()
            
            model_found = any(m.id.lower() == model_name.lower() for m in available_models)
            
            if not model_found:
                # Get available model names for suggestions
                available_names = [m.id for m in available_models] if available_models else []
                
                error_context = ModelErrorContext(
                    error_type=ModelErrorType.LM_STUDIO_MODEL_UNLOADED,
                    model_name=model_name,
                    model_type="generation",
                    operation="validate",
                    error_message=f"Model '{model_name}' is not loaded in LM Studio",
                    suggested_alternatives=available_names[:3],
                    recovery_actions=[
                        "Load the model in LM Studio interface",
                        "Check model name spelling",
                        "Use one of the available loaded models",
                        "Download the model if not present"
                    ],
                    troubleshooting_steps=[
                        "Open LM Studio and check loaded models",
                        "Verify model file exists in LM Studio models directory",
                        "Check LM Studio logs for loading errors",
                        "Try loading a different model first"
                    ]
                )
                
                execution_time = (time.time() - start_time) * 1000
                self._log_model_error(error_context, execution_time)
                
                return ModelOperationResult(
                    success=False,
                    operation="validate",
                    model_name=model_name,
                    model_type="generation",
                    error_context=error_context,
                    execution_time_ms=execution_time,
                    warnings=[f"Available models: {', '.join(available_names[:5])}"] if available_names else []
                )
            
            # Test model responsiveness
            logger.info(f"🔍 Testing model '{model_name}' responsiveness")
            status, error_message = await self.lm_studio_detector.validate_model(model_name)
            
            execution_time = (time.time() - start_time) * 1000
            
            if status == ModelStatus.LOADED:
                logger.success(f"✅ Model '{model_name}' validation successful in {execution_time:.1f}ms")
                
                return ModelOperationResult(
                    success=True,
                    operation="validate",
                    model_name=model_name,
                    model_type="generation",
                    result_data={"status": status.value, "responsive": True},
                    execution_time_ms=execution_time
                )
            else:
                error_context = ModelErrorContext(
                    error_type=ModelErrorType.LM_STUDIO_MODEL_UNLOADED,
                    model_name=model_name,
                    model_type="generation",
                    operation="validate",
                    error_message=error_message or f"Model status: {status.value}",
                    recovery_actions=[
                        "Wait for model to finish loading",
                        "Restart LM Studio if model is stuck",
                        "Try a different model",
                        "Check LM Studio logs for errors"
                    ]
                )
                
                self._log_model_error(error_context, execution_time)
                
                return ModelOperationResult(
                    success=False,
                    operation="validate",
                    model_name=model_name,
                    model_type="generation",
                    error_context=error_context,
                    execution_time_ms=execution_time
                )
        
        except Exception as e:
            execution_time = (time.time() - start_time) * 1000
            
            error_context = self._create_error_context(
                e, "validate", model_name, "generation", {"base_url": base_url}
            )
            
            self._log_model_error(error_context, execution_time)
            
            return ModelOperationResult(
                success=False,
                operation="validate",
                model_name=model_name,
                model_type="generation",
                error_context=error_context,
                execution_time_ms=execution_time
            )
    
    def get_error_statistics(self) -> Dict[str, Any]:
        """Get comprehensive error statistics and patterns."""
        
        total_errors = len(self._error_history)
        
        if total_errors == 0:
            return {
                "total_errors": 0,
                "error_rate": 0.0,
                "most_common_errors": [],
                "most_problematic_models": [],
                "recovery_success_rate": 0.0
            }
        
        # Count error types
        error_type_counts = {}
        model_error_counts = {}
        operation_error_counts = {}
        
        for error in self._error_history:
            # Count by error type
            error_type = error.error_type.value
            error_type_counts[error_type] = error_type_counts.get(error_type, 0) + 1
            
            # Count by model
            model_error_counts[error.model_name] = model_error_counts.get(error.model_name, 0) + 1
            
            # Count by operation
            operation_error_counts[error.operation] = operation_error_counts.get(error.operation, 0) + 1
        
        # Calculate success rates
        total_operations = sum(
            sum(stats.values()) for stats in self._operation_stats.values()
        )
        total_successes = sum(
            stats["success"] for stats in self._operation_stats.values()
        )
        total_fallbacks = sum(
            stats["fallback"] for stats in self._operation_stats.values()
        )
        
        success_rate = (total_successes / max(total_operations, 1)) * 100
        recovery_rate = (total_fallbacks / max(total_errors, 1)) * 100
        
        # Get top issues
        most_common_errors = sorted(
            error_type_counts.items(), key=lambda x: x[1], reverse=True
        )[:5]
        
        most_problematic_models = sorted(
            model_error_counts.items(), key=lambda x: x[1], reverse=True
        )[:5]
        
        return {
            "total_errors": total_errors,
            "total_operations": total_operations,
            "success_rate_percent": round(success_rate, 2),
            "recovery_success_rate_percent": round(recovery_rate, 2),
            "most_common_errors": most_common_errors,
            "most_problematic_models": most_problematic_models,
            "operation_stats": self._operation_stats,
            "error_by_operation": operation_error_counts
        }
    
    def generate_troubleshooting_guide(self) -> str:
        """Generate a comprehensive troubleshooting guide based on error history."""
        
        guide_sections = []
        
        # Header
        guide_sections.append("# Model Configuration Troubleshooting Guide")
        guide_sections.append("")
        guide_sections.append("This guide provides solutions for common model configuration issues.")
        guide_sections.append("")
        
        # Common issues section
        guide_sections.append("## Common Issues and Solutions")
        guide_sections.append("")
        
        for error_category, pattern_info in self._error_patterns.items():
            guide_sections.append(f"### {error_category.replace('_', ' ').title()}")
            guide_sections.append("")
            
            guide_sections.append("**Symptoms:**")
            for pattern in pattern_info["patterns"]:
                guide_sections.append(f"- {pattern}")
            guide_sections.append("")
            
            guide_sections.append("**Solutions:**")
            for solution in pattern_info["solutions"]:
                guide_sections.append(f"- {solution}")
            guide_sections.append("")
        
        # Model-specific guidance
        guide_sections.append("## Model-Specific Guidance")
        guide_sections.append("")
        
        guide_sections.append("### Embedding Models")
        guide_sections.append("- **Recommended**: all-MiniLM-L6-v2 (fast, reliable)")
        guide_sections.append("- **High Quality**: all-mpnet-base-v2 (slower, better quality)")
        guide_sections.append("- **Memory Issues**: Use all-MiniLM-L6-v2 or switch to CPU")
        guide_sections.append("")
        
        guide_sections.append("### Reranking Models")
        guide_sections.append("- **Recommended**: cross-encoder/ms-marco-MiniLM-L6-v2")
        guide_sections.append("- **High Quality**: cross-encoder/ms-marco-MiniLM-L12-v2")
        guide_sections.append("- **Performance Issues**: Disable reranking or use smaller model")
        guide_sections.append("")
        
        guide_sections.append("### Generation Models (LM Studio)")
        guide_sections.append("- **Connection Issues**: Ensure LM Studio is running on port 1234")
        guide_sections.append("- **Model Loading**: Load model in LM Studio interface first")
        guide_sections.append("- **Performance**: Use smaller models (4B parameters or less)")
        guide_sections.append("")
        
        # System requirements
        guide_sections.append("## System Requirements")
        guide_sections.append("")
        guide_sections.append("### Minimum Requirements")
        guide_sections.append("- **RAM**: 4GB available memory")
        guide_sections.append("- **Storage**: 2GB free space for models")
        guide_sections.append("- **Python**: 3.8 or higher")
        guide_sections.append("")
        
        guide_sections.append("### Recommended Requirements")
        guide_sections.append("- **RAM**: 8GB+ available memory")
        guide_sections.append("- **GPU**: NVIDIA GPU with 4GB+ VRAM (optional)")
        guide_sections.append("- **Storage**: 10GB+ free space")
        guide_sections.append("")
        
        # Diagnostic commands
        guide_sections.append("## Diagnostic Commands")
        guide_sections.append("")
        guide_sections.append("### Check System Resources")
        guide_sections.append("```python")
        guide_sections.append("import psutil")
        guide_sections.append("print(f'Available RAM: {psutil.virtual_memory().available // (1024**3)}GB')")
        guide_sections.append("print(f'Free disk space: {psutil.disk_usage(\"/\").free // (1024**3)}GB')")
        guide_sections.append("```")
        guide_sections.append("")
        
        guide_sections.append("### Check GPU Availability")
        guide_sections.append("```python")
        guide_sections.append("import torch")
        guide_sections.append("print(f'CUDA available: {torch.cuda.is_available()}')")
        guide_sections.append("if torch.cuda.is_available():")
        guide_sections.append("    print(f'GPU count: {torch.cuda.device_count()}')")
        guide_sections.append("    print(f'GPU memory: {torch.cuda.get_device_properties(0).total_memory // (1024**3)}GB')")
        guide_sections.append("```")
        guide_sections.append("")
        
        guide_sections.append("### Test LM Studio Connection")
        guide_sections.append("```bash")
        guide_sections.append("curl http://localhost:1234/v1/models")
        guide_sections.append("```")
        guide_sections.append("")
        
        # Error statistics if available
        stats = self.get_error_statistics()
        if stats["total_errors"] > 0:
            guide_sections.append("## Current Error Statistics")
            guide_sections.append("")
            guide_sections.append(f"- **Total Errors**: {stats['total_errors']}")
            guide_sections.append(f"- **Success Rate**: {stats['success_rate_percent']}%")
            guide_sections.append(f"- **Recovery Rate**: {stats['recovery_success_rate_percent']}%")
            guide_sections.append("")
            
            if stats["most_common_errors"]:
                guide_sections.append("### Most Common Errors")
                for error_type, count in stats["most_common_errors"]:
                    guide_sections.append(f"- **{error_type}**: {count} occurrences")
                guide_sections.append("")
        
        # Contact information
        guide_sections.append("## Getting Help")
        guide_sections.append("")
        guide_sections.append("If you continue to experience issues:")
        guide_sections.append("1. Check the application logs for detailed error messages")
        guide_sections.append("2. Try the diagnostic commands above")
        guide_sections.append("3. Use fallback models when available")
        guide_sections.append("4. Consider reducing model complexity or switching to CPU")
        guide_sections.append("")
        
        return "\n".join(guide_sections)


# Global model error handler instance
_global_model_error_handler: Optional[ModelConfigurationErrorHandler] = None


def get_model_error_handler() -> ModelConfigurationErrorHandler:
    """Get or create global model error handler instance."""
    global _global_model_error_handler
    
    if _global_model_error_handler is None:
        _global_model_error_handler = ModelConfigurationErrorHandler()
    
    return _global_model_error_handler


# Convenience decorators and functions
def with_model_error_handling(
    operation: str,
    model_name: str,
    model_type: str,
    enable_fallback: bool = True,
    fallback_models: Optional[List[str]] = None
):
    """Convenience decorator using global model error handler."""
    return get_model_error_handler().with_model_error_handling(
        operation, model_name, model_type, enable_fallback, fallback_models
    )


async def validate_lm_studio_model_with_recovery(
    model_name: str, 
    base_url: str = "http://localhost:1234/v1"
) -> ModelOperationResult:
    """Convenience function for LM Studio validation with recovery."""
    return await get_model_error_handler().validate_lm_studio_with_recovery(
        model_name, base_url
    )


def generate_model_troubleshooting_guide() -> str:
    """Generate troubleshooting guide using global error handler."""
    return get_model_error_handler().generate_troubleshooting_guide()


def get_model_error_statistics() -> Dict[str, Any]:
    """Get error statistics using global error handler."""
    return get_model_error_handler().get_error_statistics()


if __name__ == "__main__":
    """Test the model error handling system."""
    import argparse
    import asyncio
    
    parser = argparse.ArgumentParser(description="Test Model Configuration Error Handling")
    parser.add_argument("--test-model", default="all-MiniLM-L6-v2",
                       help="Model to test")
    parser.add_argument("--test-lm-studio", action="store_true",
                       help="Test LM Studio validation")
    parser.add_argument("--generate-guide", action="store_true",
                       help="Generate troubleshooting guide")
    parser.add_argument("--show-stats", action="store_true",
                       help="Show error statistics")
    
    args = parser.parse_args()
    
    # Initialize error handler
    error_handler = get_model_error_handler()
    
    print("🧪 Testing Model Configuration Error Handling System")
    print("=" * 60)
    
    if args.test_lm_studio:
        print("\n🔍 Testing LM Studio validation with error handling...")
        
        async def test_lm_studio():
            result = await error_handler.validate_lm_studio_with_recovery("qwen3-4b-instruct")
            print(f"Result: {'✅ Success' if result.success else '❌ Failed'}")
            if result.error_context:
                print(f"Error Type: {result.error_context.error_type.value}")
                print(f"Recovery Actions: {len(result.error_context.recovery_actions)}")
        
        asyncio.run(test_lm_studio())
    
    if args.generate_guide:
        print("\n📖 Generating troubleshooting guide...")
        guide = error_handler.generate_troubleshooting_guide()
        
        # Save to file
        guide_path = Path("MODEL_TROUBLESHOOTING_GUIDE.md")
        guide_path.write_text(guide)
        print(f"✅ Troubleshooting guide saved to: {guide_path}")
    
    if args.show_stats:
        print("\n📊 Error Statistics:")
        stats = error_handler.get_error_statistics()
        for key, value in stats.items():
            print(f"  {key}: {value}")
    
    print("\n✅ Model error handling system test completed")