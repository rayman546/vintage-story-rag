#!/usr/bin/env python3
"""
LM Studio Model Detection and Validation System

This module provides functionality to detect and validate models available in LM Studio
through its OpenAI-compatible API. It includes connection testing, model status checking,
and dynamic model metadata inference for unknown models.

Addresses Requirements: 2.2, 6.1, 6.2, 7.1
"""

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple
from enum import Enum
import aiohttp
import json
from urllib.parse import urljoin, urlparse

from model_config import ModelInfo, ModelSize, ModelSpeed, ValidationResult


class ModelStatus(Enum):
    """Model status in LM Studio."""
    LOADED = "loaded"
    LOADING = "loading"
    ERROR = "error"
    NOT_FOUND = "not_found"
    UNKNOWN = "unknown"


@dataclass
class LMStudioModel:
    """
    Represents a model detected in LM Studio.
    
    This class stores information about models available in LM Studio,
    including their status, metadata, and performance characteristics.
    """
    
    id: str
    object: str = "model"
    created: Optional[int] = None
    owned_by: str = "lm-studio"
    
    # LM Studio specific fields
    status: ModelStatus = ModelStatus.UNKNOWN
    size_bytes: Optional[int] = None
    architecture: Optional[str] = None
    parameter_count: Optional[str] = None
    quantization: Optional[str] = None
    
    # Inferred metadata
    inferred_info: Optional[ModelInfo] = None
    last_checked: Optional[float] = None
    
    # Connection test results
    is_responsive: bool = False
    response_time_ms: Optional[float] = None
    error_message: Optional[str] = None


@dataclass
class LMStudioConnection:
    """
    Represents connection information and status for LM Studio.
    """
    
    url: str
    api_key: str = "lm-studio"
    
    # Connection status
    is_connected: bool = False
    is_api_available: bool = False
    last_check_time: Optional[float] = None
    
    # Server information
    server_version: Optional[str] = None
    supported_endpoints: List[str] = field(default_factory=list)
    
    # Error information
    connection_error: Optional[str] = None
    last_error_time: Optional[float] = None


class LMStudioModelDetector:
    """
    LM Studio model detection and validation system.
    
    This class provides comprehensive functionality for detecting models available
    in LM Studio, validating their status, and inferring metadata for unknown models.
    It includes connection testing, error handling, and fallback mechanisms.
    
    Addresses Requirements: 2.2, 6.1, 6.2, 7.1
    """
    
    def __init__(self, base_url: str = "http://localhost:1234/v1", api_key: str = "lm-studio"):
        """
        Initialize the LM Studio model detector.
        
        Args:
            base_url: Base URL for LM Studio API
            api_key: API key for LM Studio (usually not required)
        """
        self.logger = logging.getLogger(__name__)
        
        # Ensure base URL ends with slash for proper URL joining
        if not base_url.endswith('/'):
            base_url += '/'
        
        self.connection = LMStudioConnection(url=base_url, api_key=api_key)
        
        # Model cache
        self._model_cache: Dict[str, LMStudioModel] = {}
        self._cache_valid_until: Optional[float] = None
        self._cache_duration = 300.0  # 5 minutes
        
        # HTTP session configuration
        self._session: Optional[aiohttp.ClientSession] = None
        self._timeout = aiohttp.ClientTimeout(total=10.0, connect=5.0)
        
        # Known model patterns for inference
        self._model_patterns = {
            "qwen": {"architecture": "qwen", "typical_sizes": ["1.8B", "4B", "7B", "14B", "32B", "72B"]},
            "llama": {"architecture": "llama", "typical_sizes": ["7B", "13B", "30B", "65B"]},
            "mistral": {"architecture": "mistral", "typical_sizes": ["7B", "8x7B"]},
            "phi": {"architecture": "phi", "typical_sizes": ["2.7B", "3B"]},
            "gemma": {"architecture": "gemma", "typical_sizes": ["2B", "7B"]},
            "codellama": {"architecture": "codellama", "typical_sizes": ["7B", "13B", "34B"]},
        }
    
    async def __aenter__(self):
        """Async context manager entry."""
        await self._ensure_session()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self._close_session()
    
    async def _ensure_session(self):
        """Ensure HTTP session is available."""
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=self._timeout,
                headers={
                    "Authorization": f"Bearer {self.connection.api_key}",
                    "Content-Type": "application/json"
                }
            )
    
    async def _close_session(self):
        """Close HTTP session if open."""
        if self._session and not self._session.closed:
            await self._session.close()
            self._session = None
    
    async def test_connection(self) -> bool:
        """
        Test connection to LM Studio API.
        
        Returns:
            True if connection is successful, False otherwise
        """
        await self._ensure_session()
        
        try:
            # Test basic connectivity
            models_url = urljoin(self.connection.url, "models")
            
            async with self._session.get(models_url) as response:
                if response.status == 200:
                    self.connection.is_connected = True
                    self.connection.is_api_available = True
                    self.connection.connection_error = None
                    
                    # Try to get server information
                    try:
                        data = await response.json()
                        if isinstance(data, dict) and "data" in data:
                            self.connection.supported_endpoints.append("models")
                    except Exception as e:
                        self.logger.debug(f"Could not parse models response: {e}")
                    
                    self.logger.info(f"Successfully connected to LM Studio at {self.connection.url}")
                    return True
                else:
                    error_msg = f"HTTP {response.status}: {response.reason}"
                    self.connection.connection_error = error_msg
                    self.logger.warning(f"LM Studio API returned error: {error_msg}")
                    return False
        
        except aiohttp.ClientConnectorError as e:
            error_msg = f"Connection failed: {str(e)}"
            self.connection.connection_error = error_msg
            self.connection.is_connected = False
            self.connection.is_api_available = False
            self.logger.warning(f"Cannot connect to LM Studio: {error_msg}")
            return False
        
        except aiohttp.ClientTimeout as e:
            error_msg = f"Connection timeout: {str(e)}"
            self.connection.connection_error = error_msg
            self.connection.is_connected = False
            self.connection.is_api_available = False
            self.logger.warning(f"LM Studio connection timeout: {error_msg}")
            return False
        
        except Exception as e:
            error_msg = f"Unexpected error: {str(e)}"
            self.connection.connection_error = error_msg
            self.connection.is_connected = False
            self.connection.is_api_available = False
            self.logger.error(f"Unexpected error testing LM Studio connection: {error_msg}")
            return False
    
    async def get_available_models(self, force_refresh: bool = False) -> List[LMStudioModel]:
        """
        Get list of available models from LM Studio.
        
        Args:
            force_refresh: Force refresh of model cache
            
        Returns:
            List of LMStudioModel objects
        """
        # Check cache validity
        current_time = asyncio.get_event_loop().time()
        if (not force_refresh and 
            self._cache_valid_until and 
            current_time < self._cache_valid_until and 
            self._model_cache):
            self.logger.debug("Returning cached model list")
            return list(self._model_cache.values())
        
        await self._ensure_session()
        
        try:
            models_url = urljoin(self.connection.url, "models")
            self.logger.debug(f"Requesting models from: {models_url}")
            
            async with self._session.get(models_url) as response:
                if response.status != 200:
                    error_text = await response.text()
                    self.logger.error(f"Failed to get models: HTTP {response.status} - {error_text}")
                    return []
                
                try:
                    data = await response.json()
                    self.logger.debug(f"LM Studio models response: {data}")
                except Exception as e:
                    response_text = await response.text()
                    self.logger.error(f"Failed to parse JSON response: {e}")
                    self.logger.debug(f"Raw response: {response_text}")
                    return []
                
                models = []
                
                # Handle different response formats
                if isinstance(data, dict) and "data" in data:
                    # Standard OpenAI format
                    model_list = data["data"]
                elif isinstance(data, list):
                    # Direct list format
                    model_list = data
                elif isinstance(data, dict) and "models" in data:
                    # Alternative format with "models" key
                    model_list = data["models"]
                else:
                    self.logger.error(f"Unexpected response format from LM Studio: {type(data)}")
                    self.logger.error(f"Response data: {data}")
                    return []
                
                for model_data in model_list:
                    try:
                        model = self._parse_model_data(model_data)
                        models.append(model)
                        self._model_cache[model.id] = model
                    except Exception as e:
                        self.logger.warning(f"Failed to parse model data: {e}")
                        self.logger.debug(f"Model data: {model_data}")
                        continue
                
                # Update cache validity
                self._cache_valid_until = current_time + self._cache_duration
                
                self.logger.info(f"Retrieved {len(models)} models from LM Studio")
                return models
        
        except Exception as e:
            self.logger.error(f"Error getting available models: {e}")
            return []
    
    def _parse_model_data(self, model_data: Dict[str, Any]) -> LMStudioModel:
        """
        Parse model data from LM Studio API response.
        
        Args:
            model_data: Raw model data from API
            
        Returns:
            LMStudioModel object
        """
        model = LMStudioModel(
            id=model_data.get("id", "unknown"),
            object=model_data.get("object", "model"),
            created=model_data.get("created"),
            owned_by=model_data.get("owned_by", "lm-studio")
        )
        
        # Extract LM Studio specific fields if available
        if "size" in model_data:
            model.size_bytes = model_data["size"]
        
        # Infer model metadata
        model.inferred_info = self._infer_model_metadata(model.id)
        model.last_checked = asyncio.get_event_loop().time()
        
        return model
    
    def _infer_model_metadata(self, model_id: str) -> ModelInfo:
        """
        Infer model metadata from model ID/name.
        
        Args:
            model_id: Model identifier
            
        Returns:
            ModelInfo object with inferred metadata
        """
        model_id_lower = model_id.lower()
        
        # Determine architecture and size
        architecture = "unknown"
        parameter_count = "unknown"
        size_category = ModelSize.MEDIUM
        speed_category = ModelSpeed.MEDIUM
        estimated_memory = 2000  # Default estimate
        
        # Pattern matching for known architectures
        for pattern, info in self._model_patterns.items():
            if pattern in model_id_lower:
                architecture = info["architecture"]
                
                # Try to extract parameter count
                for size in info["typical_sizes"]:
                    if size.lower() in model_id_lower:
                        parameter_count = size
                        
                        # Estimate memory and performance based on size
                        if "B" in size:
                            try:
                                param_num = float(size.replace("B", ""))
                                if param_num <= 3:
                                    size_category = ModelSize.SMALL
                                    speed_category = ModelSpeed.FAST
                                    estimated_memory = int(param_num * 800)  # ~800MB per B
                                elif param_num <= 8:
                                    size_category = ModelSize.MEDIUM
                                    speed_category = ModelSpeed.MEDIUM
                                    estimated_memory = int(param_num * 600)  # ~600MB per B
                                else:
                                    size_category = ModelSize.LARGE
                                    speed_category = ModelSpeed.SLOW
                                    estimated_memory = int(param_num * 500)  # ~500MB per B
                            except ValueError:
                                pass
                        break
                break
        
        # Create ModelInfo with inferred data
        return ModelInfo(
            name=model_id,
            model_type="generation",
            size=size_category,
            speed=speed_category,
            memory_mb=estimated_memory,
            max_sequence_length=8192,  # Common default
            description=f"LM Studio model: {model_id}",
            recommended_use_cases=[
                "Text generation",
                "Question answering",
                "Instruction following"
            ],
            performance_notes=[
                f"Inferred architecture: {architecture}",
                f"Estimated parameters: {parameter_count}",
                "Performance estimates based on model name pattern matching"
            ],
            compatibility_notes=[
                "Requires LM Studio or compatible OpenAI API server",
                "Performance depends on hardware and quantization"
            ],
            min_memory_mb=estimated_memory,
            recommended_memory_mb=int(estimated_memory * 1.5),
            supports_gpu=True,
            supports_cpu=True
        )
    
    async def validate_model(self, model_id: str) -> Tuple[ModelStatus, Optional[str]]:
        """
        Validate if a specific model is loaded and responsive.
        
        Args:
            model_id: Model identifier to validate
            
        Returns:
            Tuple of (ModelStatus, error_message)
        """
        await self._ensure_session()
        
        try:
            # First check if model exists in available models
            models = await self.get_available_models()
            model_found = any(m.id == model_id for m in models)
            
            if not model_found:
                return ModelStatus.NOT_FOUND, f"Model '{model_id}' not found in LM Studio"
            
            # Test model responsiveness with a simple completion request
            completion_url = urljoin(self.connection.url, "completions")
            
            test_payload = {
                "model": model_id,
                "prompt": "Hello",
                "max_tokens": 1,
                "temperature": 0.1
            }
            
            start_time = asyncio.get_event_loop().time()
            
            async with self._session.post(completion_url, json=test_payload) as response:
                end_time = asyncio.get_event_loop().time()
                response_time = (end_time - start_time) * 1000  # Convert to ms
                
                if response.status == 200:
                    # Update model cache with response time
                    if model_id in self._model_cache:
                        self._model_cache[model_id].is_responsive = True
                        self._model_cache[model_id].response_time_ms = response_time
                        self._model_cache[model_id].error_message = None
                    
                    return ModelStatus.LOADED, None
                
                elif response.status == 503:
                    return ModelStatus.LOADING, "Model is currently loading"
                
                else:
                    error_text = await response.text()
                    error_msg = f"HTTP {response.status}: {error_text}"
                    
                    # Update model cache with error
                    if model_id in self._model_cache:
                        self._model_cache[model_id].is_responsive = False
                        self._model_cache[model_id].error_message = error_msg
                    
                    return ModelStatus.ERROR, error_msg
        
        except aiohttp.ClientTimeout:
            error_msg = "Model validation timeout - model may be loading or unresponsive"
            return ModelStatus.LOADING, error_msg
        
        except Exception as e:
            error_msg = f"Model validation failed: {str(e)}"
            self.logger.error(f"Model validation exception: {e}")
            return ModelStatus.ERROR, error_msg
    
    async def get_model_status(self, model_id: str) -> Dict[str, Any]:
        """
        Get comprehensive status information for a model.
        
        Args:
            model_id: Model identifier
            
        Returns:
            Dictionary with model status information
        """
        status, error_message = await self.validate_model(model_id)
        
        model_info = self._model_cache.get(model_id)
        
        return {
            "model_id": model_id,
            "status": status.value,
            "is_responsive": status == ModelStatus.LOADED,
            "error_message": error_message,
            "response_time_ms": model_info.response_time_ms if model_info else None,
            "last_checked": model_info.last_checked if model_info else None,
            "inferred_metadata": model_info.inferred_info.__dict__ if model_info and model_info.inferred_info else None
        }
    
    def get_fallback_models(self, preferred_model: str) -> List[str]:
        """
        Get list of fallback models when preferred model is not available.
        
        Args:
            preferred_model: The preferred model that's not available
            
        Returns:
            List of alternative model IDs
        """
        fallbacks = []
        
        # Get all available models
        cached_models = list(self._model_cache.values())
        
        if not cached_models:
            return fallbacks
        
        # Sort by responsiveness and performance
        responsive_models = [m for m in cached_models if m.is_responsive]
        
        # Prefer models with similar characteristics to the preferred model
        preferred_lower = preferred_model.lower()
        
        # First, try models with similar names/architectures
        similar_models = []
        other_models = []
        
        for model in responsive_models:
            model_lower = model.id.lower()
            
            # Check for similar architecture patterns
            is_similar = False
            for pattern in self._model_patterns.keys():
                if pattern in preferred_lower and pattern in model_lower:
                    is_similar = True
                    break
            
            if is_similar:
                similar_models.append(model)
            else:
                other_models.append(model)
        
        # Sort similar models by performance (faster first)
        similar_models.sort(key=lambda m: m.response_time_ms or float('inf'))
        other_models.sort(key=lambda m: m.response_time_ms or float('inf'))
        
        # Combine lists
        for model in similar_models + other_models:
            if model.id != preferred_model:
                fallbacks.append(model.id)
        
        return fallbacks[:3]  # Return top 3 fallbacks
    
    async def create_validation_result(self, model_id: str) -> ValidationResult:
        """
        Create a comprehensive validation result for a model.
        
        Args:
            model_id: Model identifier to validate
            
        Returns:
            ValidationResult object with comprehensive validation information
        """
        result = ValidationResult()
        
        # Test connection first
        if not await self.test_connection():
            result.add_error(f"Cannot connect to LM Studio at {self.connection.url}")
            result.add_error(f"Connection error: {self.connection.connection_error}")
            return result
        
        # Validate specific model
        status, error_message = await self.validate_model(model_id)
        
        if status == ModelStatus.NOT_FOUND:
            result.add_error(f"Model '{model_id}' not found in LM Studio")
            
            # Suggest available alternatives
            models = await self.get_available_models()
            if models:
                available_names = [m.id for m in models]
                result.add_recommendation(f"Available models: {', '.join(available_names[:5])}")
            else:
                result.add_recommendation("No models are currently loaded in LM Studio")
        
        elif status == ModelStatus.LOADING:
            result.add_warning(f"Model '{model_id}' is currently loading")
            result.add_recommendation("Please wait for the model to finish loading before using it")
        
        elif status == ModelStatus.ERROR:
            result.add_error(f"Model '{model_id}' has errors: {error_message}")
            
            # Suggest fallback models
            fallbacks = self.get_fallback_models(model_id)
            if fallbacks:
                result.add_recommendation(f"Consider using fallback models: {', '.join(fallbacks[:3])}")
        
        elif status == ModelStatus.LOADED:
            result.add_recommendation(f"Model '{model_id}' is loaded and responsive")
            
            # Add performance information if available
            model_info = self._model_cache.get(model_id)
            if model_info and model_info.response_time_ms:
                if model_info.response_time_ms > 1000:
                    result.add_performance_warning(
                        f"Model response time ({model_info.response_time_ms:.1f}ms) is high"
                    )
                else:
                    result.add_recommendation(
                        f"Model response time: {model_info.response_time_ms:.1f}ms"
                    )
        
        # Add general recommendations
        result.add_recommendation("Ensure LM Studio is running and has models loaded")
        result.add_recommendation("Check LM Studio logs if models fail to load")
        
        return result


# Convenience functions for integration with existing code

async def detect_lm_studio_models(base_url: str = "http://localhost:1234/v1") -> List[Dict[str, Any]]:
    """
    Convenience function to detect LM Studio models.
    
    Args:
        base_url: LM Studio API base URL
        
    Returns:
        List of model information dictionaries
    """
    async with LMStudioModelDetector(base_url) as detector:
        models = await detector.get_available_models()
        return [
            {
                "id": model.id,
                "status": model.status.value,
                "is_responsive": model.is_responsive,
                "inferred_info": model.inferred_info.__dict__ if model.inferred_info else None
            }
            for model in models
        ]


async def validate_lm_studio_model(model_id: str, base_url: str = "http://localhost:1234/v1") -> Dict[str, Any]:
    """
    Convenience function to validate a specific LM Studio model.
    
    Args:
        model_id: Model identifier to validate
        base_url: LM Studio API base URL
        
    Returns:
        Model validation information dictionary
    """
    async with LMStudioModelDetector(base_url) as detector:
        return await detector.get_model_status(model_id)


async def test_lm_studio_connection(base_url: str = "http://localhost:1234/v1") -> Dict[str, Any]:
    """
    Convenience function to test LM Studio connection.
    
    Args:
        base_url: LM Studio API base URL
        
    Returns:
        Connection status information dictionary
    """
    async with LMStudioModelDetector(base_url) as detector:
        is_connected = await detector.test_connection()
        return {
            "is_connected": is_connected,
            "url": detector.connection.url,
            "error": detector.connection.connection_error
        }