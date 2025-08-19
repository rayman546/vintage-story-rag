#!/usr/bin/env python3
"""
Runtime Model Switching System for Vintage Story RAG

This module provides comprehensive runtime model switching capabilities including:
- Atomic model switching to avoid partial states
- Proper cleanup of old models to free memory
- Model switching validation and compatibility checking
- Progress tracking and status reporting
- Thread-safe operations for concurrent access

Addresses Requirements: 1.1, 2.1, 3.1
"""

print("Starting model_switcher.py imports...")

import gc
import time
import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Callable, Union
from enum import Enum
from contextlib import contextmanager
import logging

print("Basic imports completed...")

# Sentence transformers for model loading
try:
    from sentence_transformers import SentenceTransformer, CrossEncoder
except ImportError:
    SentenceTransformer = None
    CrossEncoder = None

# Import our configuration and validation systems
try:
    from model_config import ModelConfiguration, ModelInfo, ValidationResult, ModelRegistry
    from model_validator import ModelValidator
    from lm_studio_detector import LMStudioModelDetector
except ImportError as e:
    logger.warning(f"Import error in model_switcher: {e}")
    # Create dummy classes for testing
    class ModelConfiguration: pass
    class ModelInfo: pass
    class ValidationResult: pass
    class ModelRegistry: pass
    class ModelValidator: pass
    class LMStudioModelDetector: pass

logger = logging.getLogger(__name__)


class SwitchingStatus(Enum):
    """Status of model switching operation."""
    IDLE = "idle"
    PREPARING = "preparing"
    LOADING_NEW = "loading_new"
    VALIDATING = "validating"
    SWITCHING = "switching"
    CLEANING_UP = "cleaning_up"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ModelType(Enum):
    """Types of models that can be switched."""
    EMBEDDING = "embedding"
    RERANKER = "reranker"
    GENERATION = "generation"


@dataclass
class SwitchingProgress:
    """Progress information for model switching operation."""
    operation_id: str
    model_type: ModelType
    old_model_name: Optional[str]
    new_model_name: str
    status: SwitchingStatus
    progress_percent: float = 0.0
    current_step: str = ""
    start_time: float = field(default_factory=time.time)
    end_time: Optional[float] = None
    error_message: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    
    @property
    def duration(self) -> Optional[float]:
        """Get operation duration in seconds."""
        if self.end_time:
            return self.end_time - self.start_time
        return time.time() - self.start_time
    
    @property
    def is_complete(self) -> bool:
        """Check if operation is complete (success or failure)."""
        return self.status in [SwitchingStatus.COMPLETED, SwitchingStatus.FAILED, SwitchingStatus.CANCELLED]


@dataclass
class ModelSwitchingResult:
    """Result of a model switching operation."""
    success: bool
    operation_id: str
    model_type: ModelType
    old_model_name: Optional[str]
    new_model_name: str
    duration: float
    memory_freed_mb: Optional[float] = None
    memory_allocated_mb: Optional[float] = None
    validation_result: Optional[ValidationResult] = None
    error_message: Optional[str] = None
    warnings: List[str] = field(default_factory=list)


class MemoryTracker:
    """Helper class for tracking memory usage during model operations."""
    
    def __init__(self):
        self._peak_usage = 0.0
    
    def get_memory_usage(self) -> float:
        """Get current memory usage in MB."""
        try:
            import psutil
            process = psutil.Process()
            memory_mb = process.memory_info().rss / 1024 / 1024
            self._peak_usage = max(self._peak_usage, memory_mb)
            return memory_mb
        except ImportError:
            # Fallback to basic memory tracking
            import gc
            gc.collect()
            return 0.0  # Cannot determine without psutil
    
    def get_peak_memory_usage(self) -> float:
        """Get peak memory usage in MB."""
        return self._peak_usage
    
    def get_available_memory(self) -> float:
        """Get available system memory in MB."""
        try:
            import psutil
            return psutil.virtual_memory().available / 1024 / 1024
        except ImportError:
            return 0.0  # Cannot determine without psutil


class ModelSwitcher:
    """
    Runtime model switching system with atomic operations and proper cleanup.
    
    This class provides thread-safe model switching capabilities with:
    - Atomic switching to prevent partial states
    - Memory cleanup and garbage collection
    - Validation and compatibility checking
    - Progress tracking and status reporting
    - Rollback capabilities on failure
    
    Addresses Requirements: 1.1, 2.1, 3.1
    """
    
    def __init__(self, model_registry: ModelRegistry, model_validator: ModelValidator):
        """
        Initialize the model switcher.
        
        Args:
            model_registry: Registry containing model metadata
            model_validator: Validator for model configurations
        """
        self.model_registry = model_registry
        self.model_validator = model_validator
        self.lm_studio_detector = LMStudioModelDetector()
        
        # Thread safety
        self._lock = threading.RLock()
        self._switching_lock = threading.Lock()
        
        # Current models
        self._current_models: Dict[ModelType, Any] = {}
        self._current_config: Optional[ModelConfiguration] = None
        
        # Progress tracking
        self._active_operations: Dict[str, SwitchingProgress] = {}
        self._operation_counter = 0
        
        # Callbacks for model switching events
        self._callbacks: Dict[str, List[Callable]] = {
            "before_switch": [],
            "after_switch": [],
            "on_error": [],
            "on_progress": []
        }
        
        # Memory tracking
        self._memory_tracker = MemoryTracker()
    
    def register_callback(self, event: str, callback: Callable):
        """
        Register a callback for model switching events.
        
        Args:
            event: Event type ("before_switch", "after_switch", "on_error", "on_progress")
            callback: Callback function to register
        """
        if event in self._callbacks:
            self._callbacks[event].append(callback)
        else:
            raise ValueError(f"Unknown event type: {event}")
    
    def get_current_models(self) -> Dict[str, Optional[str]]:
        """
        Get currently loaded model names.
        
        Returns:
            Dict mapping model types to model names
        """
        with self._lock:
            return {
                "embedding": getattr(self._current_models.get(ModelType.EMBEDDING), 'model_name', None),
                "reranker": getattr(self._current_models.get(ModelType.RERANKER), 'model_name', None),
                "generation": self._current_config.lm_studio_model if self._current_config else None
            }
    
    def get_switching_status(self, operation_id: Optional[str] = None) -> Union[List[SwitchingProgress], SwitchingProgress, None]:
        """
        Get status of switching operations.
        
        Args:
            operation_id: Specific operation ID, or None for all operations
            
        Returns:
            Single progress object, list of all operations, or None if not found
        """
        with self._lock:
            if operation_id:
                return self._active_operations.get(operation_id)
            else:
                return list(self._active_operations.values())
    
    def _generate_operation_id(self) -> str:
        """Generate unique operation ID."""
        with self._lock:
            self._operation_counter += 1
            return f"switch_{self._operation_counter}_{int(time.time())}"
    
    def _update_progress(self, operation_id: str, status: SwitchingStatus, 
                        progress: float = None, step: str = None, 
                        error: str = None, warning: str = None):
        """Update progress for an operation."""
        with self._lock:
            if operation_id in self._active_operations:
                progress_obj = self._active_operations[operation_id]
                progress_obj.status = status
                
                if progress is not None:
                    progress_obj.progress_percent = progress
                if step is not None:
                    progress_obj.current_step = step
                if error is not None:
                    progress_obj.error_message = error
                if warning is not None:
                    progress_obj.warnings.append(warning)
                
                if status in [SwitchingStatus.COMPLETED, SwitchingStatus.FAILED, SwitchingStatus.CANCELLED]:
                    progress_obj.end_time = time.time()
                
                # Notify progress callbacks
                for callback in self._callbacks["on_progress"]:
                    try:
                        callback(progress_obj)
                    except Exception as e:
                        logger.warning(f"Progress callback failed: {e}")
    
    def _cleanup_old_model(self, model_type: ModelType, old_model: Any) -> float:
        """
        Clean up old model and free memory.
        
        Args:
            model_type: Type of model being cleaned up
            old_model: Model object to clean up
            
        Returns:
            Amount of memory freed in MB
        """
        if old_model is None:
            return 0.0
        
        memory_before = self._memory_tracker.get_memory_usage()
        
        try:
            # Clear model references
            if hasattr(old_model, 'cpu'):
                old_model.cpu()  # Move to CPU to free GPU memory
            
            # Delete the model
            del old_model
            
            # Force garbage collection
            gc.collect()
            
            # Additional cleanup for CUDA if available
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
            except ImportError:
                pass
            
            memory_after = self._memory_tracker.get_memory_usage()
            memory_freed = max(0.0, memory_before - memory_after)
            
            logger.info(f"Cleaned up {model_type.value} model, freed {memory_freed:.1f}MB")
            return memory_freed
            
        except Exception as e:
            logger.warning(f"Error during model cleanup: {e}")
            return 0.0
    
    def _load_new_model(self, model_type: ModelType, model_name: str, config: ModelConfiguration) -> Any:
        """
        Load a new model with proper error handling.
        
        Args:
            model_type: Type of model to load
            model_name: Name of the model to load
            config: Model configuration
            
        Returns:
            Loaded model object
            
        Raises:
            RuntimeError: If model loading fails
        """
        try:
            if model_type == ModelType.EMBEDDING:
                logger.info(f"Loading embedding model: {model_name}")
                model = SentenceTransformer(
                    model_name,
                    device=config.embedding_device,
                    backend=config.embedding_backend.value if hasattr(config.embedding_backend, 'value') else config.embedding_backend
                )
                model.model_name = model_name  # Store for reference
                return model
                
            elif model_type == ModelType.RERANKER:
                logger.info(f"Loading reranker model: {model_name}")
                model = CrossEncoder(
                    model_name,
                    device=config.reranker_device,
                    backend=config.reranker_backend.value if hasattr(config.reranker_backend, 'value') else config.reranker_backend
                )
                model.model_name = model_name  # Store for reference
                return model
                
            elif model_type == ModelType.GENERATION:
                # For generation models, we don't load them directly
                # Instead, we validate they're available in LM Studio
                logger.info(f"Validating generation model in LM Studio: {model_name}")
                
                # Check if model is available in LM Studio
                available_models = self.lm_studio_detector.get_loaded_models()
                if not any(model.get('id') == model_name for model in available_models):
                    raise RuntimeError(f"Generation model '{model_name}' not found in LM Studio")
                
                # Return a placeholder object with model info
                class GenerationModelPlaceholder:
                    def __init__(self, model_name: str):
                        self.model_name = model_name
                        self.model_type = "generation"
                
                return GenerationModelPlaceholder(model_name)
            
            else:
                raise ValueError(f"Unknown model type: {model_type}")
                
        except Exception as e:
            logger.error(f"Failed to load {model_type.value} model '{model_name}': {e}")
            raise RuntimeError(f"Model loading failed: {e}")
    
    def _validate_model_switch(self, model_type: ModelType, new_model_name: str, 
                              config: ModelConfiguration) -> ValidationResult:
        """
        Validate a model switch before execution.
        
        Args:
            model_type: Type of model to switch
            new_model_name: Name of new model
            config: Updated configuration
            
        Returns:
            ValidationResult with validation details
        """
        # Create a temporary config for validation
        temp_config = ModelConfiguration(
            embedding_model=config.embedding_model if model_type != ModelType.EMBEDDING else new_model_name,
            reranker_model=config.reranker_model if model_type != ModelType.RERANKER else new_model_name,
            lm_studio_model=config.lm_studio_model if model_type != ModelType.GENERATION else new_model_name,
            embedding_device=config.embedding_device,
            reranker_device=config.reranker_device,
            embedding_backend=config.embedding_backend,
            reranker_backend=config.reranker_backend,
            lm_studio_url=config.lm_studio_url,
            enable_performance_warnings=config.enable_performance_warnings,
            performance_target_ms=config.performance_target_ms,
            memory_limit_mb=config.memory_limit_mb
        )
        
        # Validate the configuration
        result = self.model_validator.validate_configuration(temp_config)
        
        # Additional validation for model switching
        if model_type == ModelType.GENERATION:
            # Check LM Studio connectivity
            if not self.lm_studio_detector.test_connection(config.lm_studio_url):
                result.add_error(f"Cannot connect to LM Studio at {config.lm_studio_url}")
        
        # Check memory constraints
        model_info = self.model_registry.get_model(model_type.value, new_model_name)
        if model_info:
            current_memory = self._memory_tracker.get_memory_usage()
            if current_memory + model_info.memory_mb > config.memory_limit_mb:
                result.add_resource_warning(
                    f"Loading {new_model_name} may exceed memory limit "
                    f"({current_memory + model_info.memory_mb}MB > {config.memory_limit_mb}MB)"
                )
        
        return result
    
    @contextmanager
    def _atomic_switch_context(self, operation_id: str):
        """Context manager for atomic model switching."""
        acquired = False
        try:
            # Acquire switching lock with timeout
            acquired = self._switching_lock.acquire(timeout=30.0)
            if not acquired:
                raise RuntimeError("Could not acquire switching lock - another operation in progress")
            
            yield
            
        except Exception as e:
            self._update_progress(operation_id, SwitchingStatus.FAILED, error=str(e))
            raise
        finally:
            if acquired:
                self._switching_lock.release()
    
    def switch_model(self, model_type: Union[ModelType, str], new_model_name: str, 
                    config: ModelConfiguration, force: bool = False) -> str:
        """
        Switch a model at runtime with atomic operation guarantees.
        
        Args:
            model_type: Type of model to switch
            new_model_name: Name of the new model to load
            config: Updated model configuration
            force: Force switch even if validation warnings exist
            
        Returns:
            Operation ID for tracking progress
            
        Raises:
            ValueError: If parameters are invalid
            RuntimeError: If switching fails
        """
        # Convert string to enum if needed
        if isinstance(model_type, str):
            model_type = ModelType(model_type.lower())
        
        # Generate operation ID
        operation_id = self._generate_operation_id()
        
        # Get current model name
        current_model_name = None
        with self._lock:
            current_model = self._current_models.get(model_type)
            if current_model:
                current_model_name = getattr(current_model, 'model_name', None)
        
        # Check if already using this model
        if current_model_name == new_model_name:
            logger.info(f"Model {new_model_name} is already loaded for {model_type.value}")
            return operation_id
        
        # Initialize progress tracking
        progress = SwitchingProgress(
            operation_id=operation_id,
            model_type=model_type,
            old_model_name=current_model_name,
            new_model_name=new_model_name,
            status=SwitchingStatus.PREPARING
        )
        
        with self._lock:
            self._active_operations[operation_id] = progress
        
        try:
            # Step 1: Validation
            self._update_progress(operation_id, SwitchingStatus.PREPARING, 10, "Validating model switch")
            validation_result = self._validate_model_switch(model_type, new_model_name, config)
            
            if not validation_result.is_valid and not force:
                error_msg = f"Validation failed: {'; '.join(validation_result.errors)}"
                self._update_progress(operation_id, SwitchingStatus.FAILED, error=error_msg)
                raise RuntimeError(error_msg)
            
            if validation_result.performance_warnings and not force:
                warning_msg = f"Performance warnings: {'; '.join(validation_result.performance_warnings)}"
                self._update_progress(operation_id, SwitchingStatus.PREPARING, warning=warning_msg)
            
            # Notify before_switch callbacks
            for callback in self._callbacks["before_switch"]:
                try:
                    callback(model_type, current_model_name, new_model_name)
                except Exception as e:
                    logger.warning(f"Before-switch callback failed: {e}")
            
            # Step 2: Atomic switching
            with self._atomic_switch_context(operation_id):
                # Load new model
                self._update_progress(operation_id, SwitchingStatus.LOADING_NEW, 30, f"Loading {new_model_name}")
                memory_before = self._memory_tracker.get_memory_usage()
                
                new_model = self._load_new_model(model_type, new_model_name, config)
                
                memory_after_load = self._memory_tracker.get_memory_usage()
                memory_allocated = memory_after_load - memory_before
                
                # Validate new model
                self._update_progress(operation_id, SwitchingStatus.VALIDATING, 60, "Validating new model")
                
                # Test the new model with a simple operation
                if model_type == ModelType.EMBEDDING:
                    try:
                        test_embedding = new_model.encode(["test"])
                        if test_embedding is None or len(test_embedding) == 0:
                            raise RuntimeError("Model produced invalid embeddings")
                    except Exception as e:
                        raise RuntimeError(f"New embedding model validation failed: {e}")
                
                elif model_type == ModelType.RERANKER:
                    try:
                        test_score = new_model.predict([("test query", "test document")])
                        if test_score is None:
                            raise RuntimeError("Model produced invalid reranking scores")
                    except Exception as e:
                        raise RuntimeError(f"New reranker model validation failed: {e}")
                
                # Atomic switch
                self._update_progress(operation_id, SwitchingStatus.SWITCHING, 80, "Switching models")
                
                with self._lock:
                    old_model = self._current_models.get(model_type)
                    self._current_models[model_type] = new_model
                    self._current_config = config
                
                # Cleanup old model
                self._update_progress(operation_id, SwitchingStatus.CLEANING_UP, 90, "Cleaning up old model")
                memory_freed = self._cleanup_old_model(model_type, old_model)
                
                # Complete
                self._update_progress(operation_id, SwitchingStatus.COMPLETED, 100, "Switch completed")
                
                # Notify after_switch callbacks
                for callback in self._callbacks["after_switch"]:
                    try:
                        callback(model_type, current_model_name, new_model_name, True)
                    except Exception as e:
                        logger.warning(f"After-switch callback failed: {e}")
                
                logger.info(f"Successfully switched {model_type.value} model from "
                           f"'{current_model_name}' to '{new_model_name}' "
                           f"(allocated: {memory_allocated:.1f}MB, freed: {memory_freed:.1f}MB)")
                
                return operation_id
        
        except Exception as e:
            self._update_progress(operation_id, SwitchingStatus.FAILED, error=str(e))
            
            # Notify error callbacks
            for callback in self._callbacks["on_error"]:
                try:
                    callback(model_type, new_model_name, str(e))
                except Exception as cb_error:
                    logger.warning(f"Error callback failed: {cb_error}")
            
            raise RuntimeError(f"Model switching failed: {e}")
    
    def get_switching_result(self, operation_id: str) -> Optional[ModelSwitchingResult]:
        """
        Get the result of a completed switching operation.
        
        Args:
            operation_id: ID of the operation
            
        Returns:
            ModelSwitchingResult if operation is complete, None otherwise
        """
        with self._lock:
            progress = self._active_operations.get(operation_id)
            if not progress or not progress.is_complete:
                return None
            
            return ModelSwitchingResult(
                success=progress.status == SwitchingStatus.COMPLETED,
                operation_id=operation_id,
                model_type=progress.model_type,
                old_model_name=progress.old_model_name,
                new_model_name=progress.new_model_name,
                duration=progress.duration or 0.0,
                error_message=progress.error_message,
                warnings=progress.warnings.copy()
            )
    
    def cancel_operation(self, operation_id: str) -> bool:
        """
        Cancel an ongoing switching operation.
        
        Args:
            operation_id: ID of the operation to cancel
            
        Returns:
            True if operation was cancelled, False if not found or already complete
        """
        with self._lock:
            progress = self._active_operations.get(operation_id)
            if not progress or progress.is_complete:
                return False
            
            # Can only cancel operations that haven't started the atomic switch
            if progress.status in [SwitchingStatus.PREPARING, SwitchingStatus.LOADING_NEW]:
                self._update_progress(operation_id, SwitchingStatus.CANCELLED, 
                                    step="Operation cancelled by user")
                return True
            
            return False
    
    def cleanup_completed_operations(self, max_age_seconds: float = 3600):
        """
        Clean up completed operations older than max_age_seconds.
        
        Args:
            max_age_seconds: Maximum age of completed operations to keep
        """
        current_time = time.time()
        to_remove = []
        
        with self._lock:
            for op_id, progress in self._active_operations.items():
                if (progress.is_complete and 
                    progress.end_time and 
                    current_time - progress.end_time > max_age_seconds):
                    to_remove.append(op_id)
            
            for op_id in to_remove:
                del self._active_operations[op_id]
        
        if to_remove:
            logger.debug(f"Cleaned up {len(to_remove)} completed operations")
    
    def get_memory_status(self) -> Dict[str, Any]:
        """
        Get current memory usage status.
        
        Returns:
            Dictionary with memory usage information
        """
        return {
            "current_usage_mb": self._memory_tracker.get_memory_usage(),
            "peak_usage_mb": self._memory_tracker.get_peak_memory_usage(),
            "available_mb": self._memory_tracker.get_available_memory(),
            "model_memory_estimates": {
                model_type.value: getattr(self._current_models.get(model_type), 'model_name', None)
                for model_type in ModelType
            }
        }
#
 Test the class definition
if __name__ == "__main__":
    print("Testing ModelSwitcher class definition...")
    try:
        # Create dummy registry and validator
        registry = ModelRegistry()
        validator = ModelValidator()
        switcher = ModelSwitcher(registry, validator)
        print("✅ ModelSwitcher created successfully")
        print(f"Current models: {switcher.get_current_models()}")
    except Exception as e:
        print(f"❌ Error creating ModelSwitcher: {e}")
        import traceback
        traceback.print_exc()