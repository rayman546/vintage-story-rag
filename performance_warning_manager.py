#!/usr/bin/env python3
"""
Performance Warning Manager for Vintage Story RAG System

This module provides a comprehensive performance warning system that handles all
performance-related warnings including gentle warnings for large models, memory usage
warnings, cumulative performance impact warnings, and performance optimization suggestions.

Addresses Requirements: 4.1, 4.2, 4.3, 4.4
"""

import logging
import time
import psutil
from typing import Dict, List, Optional, Tuple, Any, Set
from dataclasses import dataclass, field
from enum import Enum
import statistics
from pathlib import Path

# Import model configuration classes
from model_config import (
    ModelConfiguration, ModelInfo, ModelRegistry, ModelSize, ModelSpeed,
    PerformanceProfile, ValidationResult
)

logger = logging.getLogger(__name__)


class WarningLevel(Enum):
    """Warning severity levels."""
    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class WarningCategory(Enum):
    """Categories of performance warnings."""
    MODEL_SIZE = "model_size"
    LATENCY = "latency"
    MEMORY = "memory"
    CUMULATIVE = "cumulative"
    HARDWARE = "hardware"
    OPTIMIZATION = "optimization"


@dataclass
class PerformanceWarning:
    """Individual performance warning with details."""
    category: WarningCategory
    level: WarningLevel
    title: str
    message: str
    model_name: Optional[str] = None
    model_type: Optional[str] = None
    metric_value: Optional[float] = None
    threshold: Optional[float] = None
    suggestions: List[str] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)
    
    def __str__(self) -> str:
        """String representation of the warning."""
        level_emoji = {
            WarningLevel.INFO: "ℹ️",
            WarningLevel.LOW: "⚠️",
            WarningLevel.MEDIUM: "⚠️",
            WarningLevel.HIGH: "🚨",
            WarningLevel.CRITICAL: "🔥"
        }
        
        emoji = level_emoji.get(self.level, "⚠️")
        return f"{emoji} {self.title}: {self.message}"


@dataclass
class HardwareProfile:
    """System hardware profile for optimization suggestions."""
    total_memory_mb: int
    available_memory_mb: int
    cpu_count: int
    has_gpu: bool
    gpu_memory_mb: Optional[int] = None
    
    @classmethod
    def detect_current_system(cls) -> 'HardwareProfile':
        """Detect current system hardware profile."""
        memory = psutil.virtual_memory()
        
        # Try to detect GPU
        has_gpu = False
        gpu_memory_mb = None
        try:
            import torch
            if torch.cuda.is_available():
                has_gpu = True
                gpu_memory_mb = torch.cuda.get_device_properties(0).total_memory // (1024 * 1024)
        except ImportError:
            pass
        
        return cls(
            total_memory_mb=memory.total // (1024 * 1024),
            available_memory_mb=memory.available // (1024 * 1024),
            cpu_count=psutil.cpu_count(),
            has_gpu=has_gpu,
            gpu_memory_mb=gpu_memory_mb
        )


class PerformanceWarningManager:
    """
    Performance warning manager to handle all performance-related warnings.
    
    This class provides comprehensive performance warning functionality including:
    - Gentle warnings for large models with estimated performance impact
    - Memory usage warnings with specific thresholds
    - Cumulative performance impact warnings for multiple large models
    - Performance optimization suggestions based on current hardware
    
    Addresses Requirements: 4.1, 4.2, 4.3, 4.4
    """
    
    def __init__(
        self,
        model_registry: Optional[ModelRegistry] = None,
        target_latency_ms: float = 100.0,
        memory_warning_threshold_mb: int = 1000,
        memory_critical_threshold_mb: int = 4000,
        enable_gentle_warnings: bool = True,
        warning_cooldown_seconds: int = 300
    ):
        """
        Initialize the performance warning manager.
        
        Args:
            model_registry: Registry of available models and their metadata
            target_latency_ms: Target response time in milliseconds
            memory_warning_threshold_mb: Memory usage warning threshold in MB
            memory_critical_threshold_mb: Memory usage critical threshold in MB
            enable_gentle_warnings: Enable gentle warnings for large models
            warning_cooldown_seconds: Cooldown period between similar warnings
        """
        self.model_registry = model_registry or ModelRegistry()
        self.target_latency_ms = target_latency_ms
        self.memory_warning_threshold_mb = memory_warning_threshold_mb
        self.memory_critical_threshold_mb = memory_critical_threshold_mb
        self.enable_gentle_warnings = enable_gentle_warnings
        self.warning_cooldown_seconds = warning_cooldown_seconds
        
        # Hardware profile for optimization suggestions
        self.hardware_profile = HardwareProfile.detect_current_system()
        
        # Warning state management
        self.active_warnings: List[PerformanceWarning] = []
        self.warning_history: List[PerformanceWarning] = []
        self.last_warning_times: Dict[str, float] = {}
        
        # Performance thresholds
        self.thresholds = {
            'large_model_latency_ms': 50.0,  # Models with >50ms latency are considered slow
            'memory_usage_warning_percent': 50.0,  # Warn when using >50% of available memory
            'memory_usage_critical_percent': 80.0,  # Critical when using >80% of available memory
            'cumulative_latency_multiplier': 1.5,  # Warn when cumulative latency > 1.5x target
            'model_loading_warning_ms': 5000.0,  # Warn when model loading takes >5s
            'model_loading_critical_ms': 15000.0  # Critical when model loading takes >15s
        }
        
        logger.info(f"Performance warning manager initialized with target latency: {target_latency_ms}ms")
    
    def check_model_configuration_warnings(
        self,
        config: ModelConfiguration,
        clear_previous: bool = True
    ) -> List[PerformanceWarning]:
        """
        Check a model configuration for performance warnings.
        
        Args:
            config: Model configuration to check
            clear_previous: Whether to clear previous warnings
            
        Returns:
            List of performance warnings
            
        Addresses Requirements: 4.1, 4.2, 4.3, 4.4
        """
        if clear_previous:
            self.clear_warnings()
        
        warnings = []
        
        # 1. Check individual model warnings (Requirement 4.1)
        warnings.extend(self._check_large_model_warnings(config))
        
        # 2. Check memory usage warnings (Requirement 4.3)
        warnings.extend(self._check_memory_warnings(config))
        
        # 3. Check cumulative performance impact (Requirement 4.4)
        warnings.extend(self._check_cumulative_warnings(config))
        
        # 4. Check latency warnings and suggest alternatives (Requirement 4.2)
        warnings.extend(self._check_latency_warnings(config))
        
        # 5. Generate hardware-specific optimization suggestions
        warnings.extend(self._generate_hardware_optimizations(config))
        
        # Add warnings to active list
        for warning in warnings:
            self._add_warning(warning)
        
        return warnings
    
    def _check_large_model_warnings(self, config: ModelConfiguration) -> List[PerformanceWarning]:
        """
        Check for large model warnings with gentle messaging.
        
        Addresses Requirement 4.1: Display gentle warnings for large models
        """
        warnings = []
        
        # Check embedding model
        embedding_info = self.model_registry.get_model("embedding", config.embedding_model)
        if embedding_info and embedding_info.size == ModelSize.LARGE:
            warning = PerformanceWarning(
                category=WarningCategory.MODEL_SIZE,
                level=WarningLevel.LOW,
                title="Large Embedding Model",
                message=f"The embedding model '{config.embedding_model}' is classified as large and may impact response times. "
                       f"Expected latency: ~{embedding_info.avg_latency_ms:.1f}ms, Memory usage: ~{embedding_info.memory_mb}MB",
                model_name=config.embedding_model,
                model_type="embedding",
                metric_value=embedding_info.avg_latency_ms,
                threshold=self.thresholds['large_model_latency_ms'],
                suggestions=[
                    f"For faster responses, consider '{model.name}' (~{model.avg_latency_ms:.1f}ms)"
                    for model in self.model_registry.get_fastest_models("embedding", limit=2)
                    if model.name != config.embedding_model
                ]
            )
            warnings.append(warning)
        
        # Check reranker model
        reranker_info = self.model_registry.get_model("reranker", config.reranker_model)
        if reranker_info and reranker_info.size == ModelSize.LARGE:
            warning = PerformanceWarning(
                category=WarningCategory.MODEL_SIZE,
                level=WarningLevel.LOW,
                title="Large Reranker Model",
                message=f"The reranker model '{config.reranker_model}' is classified as large and may impact response times. "
                       f"Expected latency: ~{reranker_info.avg_latency_ms:.1f}ms, Memory usage: ~{reranker_info.memory_mb}MB",
                model_name=config.reranker_model,
                model_type="reranker",
                metric_value=reranker_info.avg_latency_ms,
                threshold=self.thresholds['large_model_latency_ms'],
                suggestions=[
                    f"For faster responses, consider '{model.name}' (~{model.avg_latency_ms:.1f}ms)"
                    for model in self.model_registry.get_fastest_models("reranker", limit=2)
                    if model.name != config.reranker_model
                ]
            )
            warnings.append(warning)
        
        # Check generation model (if available in registry)
        generation_info = self.model_registry.get_model("generation", config.lm_studio_model)
        if generation_info and generation_info.size == ModelSize.LARGE:
            warning = PerformanceWarning(
                category=WarningCategory.MODEL_SIZE,
                level=WarningLevel.MEDIUM,
                title="Large Generation Model",
                message=f"The generation model '{config.lm_studio_model}' is classified as large and will significantly impact response times. "
                       f"Expected latency: ~{generation_info.avg_latency_ms:.1f}ms, Memory usage: ~{generation_info.memory_mb}MB",
                model_name=config.lm_studio_model,
                model_type="generation",
                metric_value=generation_info.avg_latency_ms,
                threshold=self.target_latency_ms,
                suggestions=[
                    "Consider using a smaller model for faster responses",
                    "Ensure adequate GPU memory for optimal performance",
                    "Monitor actual response times and adjust expectations"
                ]
            )
            warnings.append(warning)
        
        return warnings
    
    def _check_memory_warnings(self, config: ModelConfiguration) -> List[PerformanceWarning]:
        """
        Check for memory usage warnings with specific thresholds.
        
        Addresses Requirement 4.3: Warn about resource requirements when memory usage increases
        """
        warnings = []
        
        # Calculate total estimated memory usage
        total_memory_mb = 0
        model_memory_breakdown = {}
        
        # Embedding model memory
        embedding_info = self.model_registry.get_model("embedding", config.embedding_model)
        if embedding_info:
            model_memory_breakdown["embedding"] = embedding_info.memory_mb
            total_memory_mb += embedding_info.memory_mb
        
        # Reranker model memory
        reranker_info = self.model_registry.get_model("reranker", config.reranker_model)
        if reranker_info:
            model_memory_breakdown["reranker"] = reranker_info.memory_mb
            total_memory_mb += reranker_info.memory_mb
        
        # Generation model memory
        generation_info = self.model_registry.get_model("generation", config.lm_studio_model)
        if generation_info:
            model_memory_breakdown["generation"] = generation_info.memory_mb
            total_memory_mb += generation_info.memory_mb
        
        # Check against available system memory
        memory_usage_percent = (total_memory_mb / self.hardware_profile.available_memory_mb) * 100
        
        if memory_usage_percent > self.thresholds['memory_usage_critical_percent']:
            warning = PerformanceWarning(
                category=WarningCategory.MEMORY,
                level=WarningLevel.HIGH,
                title="Critical Memory Usage",
                message=f"Model configuration will use {total_memory_mb}MB ({memory_usage_percent:.1f}%) of available memory ({self.hardware_profile.available_memory_mb}MB). "
                       f"This may cause system instability or swapping.",
                metric_value=total_memory_mb,
                threshold=self.hardware_profile.available_memory_mb * (self.thresholds['memory_usage_critical_percent'] / 100),
                suggestions=[
                    "Consider using smaller models to reduce memory usage",
                    "Close other applications to free up memory",
                    "Add more system RAM if possible",
                    f"Memory breakdown: {', '.join([f'{k}: {v}MB' for k, v in model_memory_breakdown.items()])}"
                ]
            )
            warnings.append(warning)
        
        elif memory_usage_percent > self.thresholds['memory_usage_warning_percent']:
            warning = PerformanceWarning(
                category=WarningCategory.MEMORY,
                level=WarningLevel.MEDIUM,
                title="High Memory Usage",
                message=f"Model configuration will use {total_memory_mb}MB ({memory_usage_percent:.1f}%) of available memory ({self.hardware_profile.available_memory_mb}MB). "
                       f"Monitor system performance for potential issues.",
                metric_value=total_memory_mb,
                threshold=self.hardware_profile.available_memory_mb * (self.thresholds['memory_usage_warning_percent'] / 100),
                suggestions=[
                    "Monitor system memory usage during operation",
                    "Consider smaller models if performance issues occur",
                    f"Memory breakdown: {', '.join([f'{k}: {v}MB' for k, v in model_memory_breakdown.items()])}"
                ]
            )
            warnings.append(warning)
        
        # Check against configured memory limit
        if total_memory_mb > config.memory_limit_mb:
            warning = PerformanceWarning(
                category=WarningCategory.MEMORY,
                level=WarningLevel.HIGH,
                title="Memory Limit Exceeded",
                message=f"Model configuration memory usage ({total_memory_mb}MB) exceeds configured limit ({config.memory_limit_mb}MB).",
                metric_value=total_memory_mb,
                threshold=config.memory_limit_mb,
                suggestions=[
                    f"Increase memory_limit_mb to at least {total_memory_mb}MB",
                    "Use smaller models to fit within the current limit",
                    "Review memory limit configuration"
                ]
            )
            warnings.append(warning)
        
        return warnings
    
    def _check_cumulative_warnings(self, config: ModelConfiguration) -> List[PerformanceWarning]:
        """
        Check for cumulative performance impact warnings when multiple large models are used.
        
        Addresses Requirement 4.4: Warn about cumulative performance impact of multiple large models
        """
        warnings = []
        
        # Identify large models in the configuration
        large_models = []
        total_latency_ms = 0
        total_memory_mb = 0
        
        # Check embedding model
        embedding_info = self.model_registry.get_model("embedding", config.embedding_model)
        if embedding_info:
            if embedding_info.size == ModelSize.LARGE:
                large_models.append(f"embedding ({config.embedding_model})")
            if embedding_info.avg_latency_ms:
                total_latency_ms += embedding_info.avg_latency_ms
            total_memory_mb += embedding_info.memory_mb
        
        # Check reranker model
        reranker_info = self.model_registry.get_model("reranker", config.reranker_model)
        if reranker_info:
            if reranker_info.size == ModelSize.LARGE:
                large_models.append(f"reranker ({config.reranker_model})")
            if reranker_info.avg_latency_ms:
                total_latency_ms += reranker_info.avg_latency_ms
            total_memory_mb += reranker_info.memory_mb
        
        # Check generation model
        generation_info = self.model_registry.get_model("generation", config.lm_studio_model)
        if generation_info:
            if generation_info.size == ModelSize.LARGE:
                large_models.append(f"generation ({config.lm_studio_model})")
            if generation_info.avg_latency_ms:
                total_latency_ms += generation_info.avg_latency_ms
            total_memory_mb += generation_info.memory_mb
        
        # Warn about multiple large models
        if len(large_models) >= 2:
            warning = PerformanceWarning(
                category=WarningCategory.CUMULATIVE,
                level=WarningLevel.MEDIUM,
                title="Multiple Large Models",
                message=f"Configuration uses multiple large models: {', '.join(large_models)}. "
                       f"This will significantly impact performance with estimated total latency of {total_latency_ms:.1f}ms "
                       f"and memory usage of {total_memory_mb}MB.",
                metric_value=len(large_models),
                threshold=1.0,
                suggestions=[
                    "Consider using smaller models for better performance",
                    "Prioritize which models need to be large based on your use case",
                    "Ensure adequate hardware resources for multiple large models",
                    f"Target latency ({self.target_latency_ms}ms) will likely be exceeded"
                ]
            )
            warnings.append(warning)
        
        # Warn about cumulative latency impact
        cumulative_threshold = self.target_latency_ms * self.thresholds['cumulative_latency_multiplier']
        if total_latency_ms > cumulative_threshold:
            warning = PerformanceWarning(
                category=WarningCategory.CUMULATIVE,
                level=WarningLevel.MEDIUM,
                title="Cumulative Latency Impact",
                message=f"Combined model latency ({total_latency_ms:.1f}ms) significantly exceeds target ({self.target_latency_ms}ms). "
                       f"Actual response times will likely be much higher due to sequential processing.",
                metric_value=total_latency_ms,
                threshold=cumulative_threshold,
                suggestions=[
                    "Consider faster models to meet latency targets",
                    f"Adjust target latency to {total_latency_ms * 1.2:.0f}ms for realistic expectations",
                    "Optimize model loading and caching strategies"
                ]
            )
            warnings.append(warning)
        
        return warnings
    
    def _check_latency_warnings(self, config: ModelConfiguration) -> List[PerformanceWarning]:
        """
        Check for latency warnings and suggest faster alternatives.
        
        Addresses Requirement 4.2: Suggest faster alternatives when response times exceed target
        """
        warnings = []
        
        # Calculate estimated total latency
        total_latency_ms = 0
        slow_models = []
        
        # Check each model type
        for model_type, model_name in [
            ("embedding", config.embedding_model),
            ("reranker", config.reranker_model),
            ("generation", config.lm_studio_model)
        ]:
            model_info = self.model_registry.get_model(model_type, model_name)
            if model_info and model_info.avg_latency_ms:
                total_latency_ms += model_info.avg_latency_ms
                
                # Check if individual model is slow
                if model_info.avg_latency_ms > self.thresholds['large_model_latency_ms']:
                    slow_models.append((model_type, model_name, model_info.avg_latency_ms))
        
        # Warn about total latency exceeding target
        if total_latency_ms > self.target_latency_ms:
            faster_alternatives = []
            
            # Suggest faster alternatives for each slow model
            for model_type, model_name, latency in slow_models:
                fastest_models = self.model_registry.get_fastest_models(model_type, limit=2)
                for fast_model in fastest_models:
                    if fast_model.name != model_name and fast_model.avg_latency_ms:
                        time_saved = latency - fast_model.avg_latency_ms
                        faster_alternatives.append(
                            f"Switch {model_type} to '{fast_model.name}' (save ~{time_saved:.1f}ms)"
                        )
            
            warning = PerformanceWarning(
                category=WarningCategory.LATENCY,
                level=WarningLevel.MEDIUM,
                title="Target Latency Exceeded",
                message=f"Estimated total latency ({total_latency_ms:.1f}ms) exceeds target ({self.target_latency_ms}ms). "
                       f"Consider faster model alternatives to meet performance goals.",
                metric_value=total_latency_ms,
                threshold=self.target_latency_ms,
                suggestions=faster_alternatives[:3] if faster_alternatives else [
                    "Consider using smaller, faster models",
                    "Optimize hardware setup (GPU acceleration)",
                    "Adjust target latency expectations"
                ]
            )
            warnings.append(warning)
        
        return warnings
    
    def _generate_hardware_optimizations(self, config: ModelConfiguration) -> List[PerformanceWarning]:
        """
        Generate hardware-specific optimization suggestions.
        
        Provides recommendations based on current hardware profile.
        """
        warnings = []
        
        # GPU optimization suggestions
        if not self.hardware_profile.has_gpu:
            warning = PerformanceWarning(
                category=WarningCategory.HARDWARE,
                level=WarningLevel.INFO,
                title="GPU Acceleration Unavailable",
                message="No GPU detected. Models will run on CPU which may be slower than expected.",
                suggestions=[
                    "Consider installing CUDA drivers if you have a compatible GPU",
                    "Use CPU-optimized models for better performance",
                    "Consider cloud GPU instances for better performance"
                ]
            )
            warnings.append(warning)
        
        # Memory optimization suggestions
        if self.hardware_profile.available_memory_mb < 4000:  # Less than 4GB available
            warning = PerformanceWarning(
                category=WarningCategory.HARDWARE,
                level=WarningLevel.MEDIUM,
                title="Limited System Memory",
                message=f"Only {self.hardware_profile.available_memory_mb}MB of memory available. "
                       f"Large models may cause performance issues.",
                suggestions=[
                    "Close unnecessary applications to free memory",
                    "Use smaller models to reduce memory usage",
                    "Consider adding more system RAM",
                    "Monitor memory usage during operation"
                ]
            )
            warnings.append(warning)
        
        # CPU optimization suggestions
        if self.hardware_profile.cpu_count < 4:
            warning = PerformanceWarning(
                category=WarningCategory.HARDWARE,
                level=WarningLevel.INFO,
                title="Limited CPU Cores",
                message=f"System has {self.hardware_profile.cpu_count} CPU cores. "
                       f"Model inference may be slower on systems with fewer cores.",
                suggestions=[
                    "Consider using ONNX backend for better CPU performance",
                    "Use smaller models optimized for CPU inference",
                    "Avoid running multiple models simultaneously"
                ]
            )
            warnings.append(warning)
        
        return warnings
    
    def _add_warning(self, warning: PerformanceWarning):
        """Add a warning to the active warnings list with cooldown management."""
        warning_key = f"{warning.category.value}_{warning.model_name or 'global'}"
        current_time = time.time()
        
        # Check cooldown period
        if warning_key in self.last_warning_times:
            if current_time - self.last_warning_times[warning_key] < self.warning_cooldown_seconds:
                return  # Skip duplicate warning within cooldown period
        
        self.active_warnings.append(warning)
        self.warning_history.append(warning)
        self.last_warning_times[warning_key] = current_time
    
    def clear_warnings(self):
        """Clear all active warnings."""
        self.active_warnings.clear()
    
    def get_active_warnings(self, category: Optional[WarningCategory] = None) -> List[PerformanceWarning]:
        """Get active warnings, optionally filtered by category."""
        if category:
            return [w for w in self.active_warnings if w.category == category]
        return self.active_warnings.copy()
    
    def get_warning_summary(self) -> Dict[str, Any]:
        """Get a summary of all active warnings."""
        if not self.active_warnings:
            return {
                "total_warnings": 0,
                "message": "No performance warnings detected"
            }
        
        # Group warnings by level and category
        by_level = {}
        by_category = {}
        
        for warning in self.active_warnings:
            level_key = warning.level.value
            category_key = warning.category.value
            
            by_level[level_key] = by_level.get(level_key, 0) + 1
            by_category[category_key] = by_category.get(category_key, 0) + 1
        
        return {
            "total_warnings": len(self.active_warnings),
            "by_level": by_level,
            "by_category": by_category,
            "warnings": [
                {
                    "category": w.category.value,
                    "level": w.level.value,
                    "title": w.title,
                    "message": w.message,
                    "model_name": w.model_name,
                    "suggestions": w.suggestions
                }
                for w in self.active_warnings
            ]
        }
    
    def display_warnings(self, show_suggestions: bool = True):
        """Display all active warnings in a user-friendly format."""
        if not self.active_warnings:
            print("✅ No performance warnings detected")
            return
        
        print(f"\n📊 Performance Analysis ({len(self.active_warnings)} warnings)")
        print("=" * 60)
        
        # Group warnings by level for better presentation
        warnings_by_level = {}
        for warning in self.active_warnings:
            level = warning.level
            if level not in warnings_by_level:
                warnings_by_level[level] = []
            warnings_by_level[level].append(warning)
        
        # Display warnings in order of severity
        level_order = [WarningLevel.CRITICAL, WarningLevel.HIGH, WarningLevel.MEDIUM, WarningLevel.LOW, WarningLevel.INFO]
        
        for level in level_order:
            if level not in warnings_by_level:
                continue
            
            warnings = warnings_by_level[level]
            print(f"\n{level.value.upper()} WARNINGS ({len(warnings)}):")
            
            for warning in warnings:
                print(f"  {warning}")
                
                if show_suggestions and warning.suggestions:
                    print("    Suggestions:")
                    for suggestion in warning.suggestions[:3]:  # Limit to top 3 suggestions
                        print(f"      • {suggestion}")
                print()
    
    def get_optimization_recommendations(self, config: ModelConfiguration) -> List[str]:
        """
        Get performance optimization recommendations based on current warnings.
        
        Args:
            config: Current model configuration
            
        Returns:
            List of optimization recommendations
        """
        recommendations = []
        
        # Analyze active warnings to generate recommendations
        has_memory_warnings = any(w.category == WarningCategory.MEMORY for w in self.active_warnings)
        has_latency_warnings = any(w.category == WarningCategory.LATENCY for w in self.active_warnings)
        has_large_model_warnings = any(w.category == WarningCategory.MODEL_SIZE for w in self.active_warnings)
        has_cumulative_warnings = any(w.category == WarningCategory.CUMULATIVE for w in self.active_warnings)
        
        # Memory optimization recommendations
        if has_memory_warnings:
            smallest_embedding = self.model_registry.get_smallest_models("embedding", limit=1)
            if smallest_embedding and smallest_embedding[0].name != config.embedding_model:
                recommendations.append(
                    f"Switch to smaller embedding model: {smallest_embedding[0].name} "
                    f"({smallest_embedding[0].memory_mb}MB vs current model)"
                )
            
            smallest_reranker = self.model_registry.get_smallest_models("reranker", limit=1)
            if smallest_reranker and smallest_reranker[0].name != config.reranker_model:
                recommendations.append(
                    f"Switch to smaller reranker model: {smallest_reranker[0].name} "
                    f"({smallest_reranker[0].memory_mb}MB vs current model)"
                )
        
        # Latency optimization recommendations
        if has_latency_warnings:
            fastest_embedding = self.model_registry.get_fastest_models("embedding", limit=1)
            if fastest_embedding and fastest_embedding[0].name != config.embedding_model:
                recommendations.append(
                    f"Switch to faster embedding model: {fastest_embedding[0].name} "
                    f"(~{fastest_embedding[0].avg_latency_ms:.1f}ms vs current model)"
                )
            
            fastest_reranker = self.model_registry.get_fastest_models("reranker", limit=1)
            if fastest_reranker and fastest_reranker[0].name != config.reranker_model:
                recommendations.append(
                    f"Switch to faster reranker model: {fastest_reranker[0].name} "
                    f"(~{fastest_reranker[0].avg_latency_ms:.1f}ms vs current model)"
                )
        
        # Hardware optimization recommendations
        if not self.hardware_profile.has_gpu:
            recommendations.append("Enable GPU acceleration for significant performance improvements")
        
        if self.hardware_profile.available_memory_mb < 4000:
            recommendations.append("Consider adding more system RAM for better model performance")
        
        # Configuration optimization recommendations
        if has_cumulative_warnings:
            recommendations.append(
                f"Consider increasing performance target from {config.performance_target_ms}ms "
                f"to accommodate multiple large models"
            )
        
        return recommendations[:5]  # Limit to top 5 recommendations


def create_performance_warning_manager(
    model_registry: Optional[ModelRegistry] = None,
    target_latency_ms: float = 100.0,
    **kwargs
) -> PerformanceWarningManager:
    """
    Factory function to create a PerformanceWarningManager instance.
    
    Args:
        model_registry: Optional ModelRegistry instance
        target_latency_ms: Target response time in milliseconds
        **kwargs: Additional configuration options
        
    Returns:
        PerformanceWarningManager instance
    """
    return PerformanceWarningManager(
        model_registry=model_registry,
        target_latency_ms=target_latency_ms,
        **kwargs
    )


# Example usage and testing
if __name__ == "__main__":
    # Example usage
    from model_config import ModelConfiguration, ModelRegistry
    
    # Create warning manager
    registry = ModelRegistry()
    warning_manager = PerformanceWarningManager(
        model_registry=registry,
        target_latency_ms=100.0
    )
    
    # Test with a configuration that should generate warnings
    test_config = ModelConfiguration(
        embedding_model="all-mpnet-base-v2",  # Medium size model
        reranker_model="cross-encoder/ms-marco-MiniLM-L12-v2",  # Medium size model
        lm_studio_model="qwen3-4b-instruct",  # Medium size model
        performance_target_ms=50.0,  # Aggressive target
        memory_limit_mb=1000  # Low memory limit
    )
    
    # Check for warnings
    warnings = warning_manager.check_model_configuration_warnings(test_config)
    
    # Display results
    warning_manager.display_warnings()
    
    # Get optimization recommendations
    recommendations = warning_manager.get_optimization_recommendations(test_config)
    if recommendations:
        print("\n🔧 Optimization Recommendations:")
        for i, rec in enumerate(recommendations, 1):
            print(f"  {i}. {rec}")