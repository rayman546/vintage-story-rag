#!/usr/bin/env python3
"""
Enhanced Performance Monitoring with Model Configuration Integration

This module extends the existing performance monitoring system to integrate with
model configuration, providing model-specific performance tracking, warnings,
and recommendations based on actual usage patterns.

Requirements covered: 4.1, 4.2, 4.3, 4.4
"""

import time
import threading
import psutil
import os
import json
import statistics
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, Callable
from dataclasses import dataclass, asdict, field
from datetime import datetime, timedelta
from collections import deque, defaultdict
import warnings
import logging

# Import system components
from performance_monitor import PerformanceMonitor, PerformanceMetrics, SystemResourceMetrics, PerformanceAlert
from model_config import ModelConfiguration, ModelInfo, ModelRegistry, PerformanceProfile
from query_engine import VintageStoryQueryEngine, QueryResponse, LLMResponse
from error_handling import get_error_handler


@dataclass
class ModelPerformanceMetrics:
    """Performance metrics specific to model operations."""
    timestamp: float
    model_name: str
    model_type: str  # "embedding", "reranker", "generation"
    operation: str  # "load", "inference", "unload"
    
    # Performance measurements
    operation_time_ms: float
    memory_usage_mb: float
    memory_delta_mb: float
    
    # Model-specific metrics
    batch_size: Optional[int] = None
    sequence_length: Optional[int] = None
    tokens_processed: Optional[int] = None
    
    # Quality metrics
    accuracy_score: Optional[float] = None
    confidence_score: Optional[float] = None
    
    # Resource utilization
    cpu_percent: float = 0.0
    gpu_utilization: Optional[float] = None
    
    # Error information
    error: Optional[str] = None
    warning: Optional[str] = None


@dataclass
class ModelConfigurationProfile:
    """Performance profile for a specific model configuration."""
    config_hash: str
    embedding_model: str
    reranker_model: str
    generation_model: str
    
    # Aggregate performance metrics
    total_queries: int = 0
    successful_queries: int = 0
    average_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    average_memory_mb: float = 0.0
    peak_memory_mb: float = 0.0
    
    # Model-specific breakdowns
    embedding_avg_latency_ms: float = 0.0
    reranking_avg_latency_ms: float = 0.0
    generation_avg_latency_ms: float = 0.0
    
    # Quality metrics
    average_confidence: float = 0.0
    average_accuracy: float = 0.0
    
    # Performance warnings and recommendations
    performance_warnings: List[str] = field(default_factory=list)
    optimization_recommendations: List[str] = field(default_factory=list)
    
    # Timestamps
    first_used: float = 0.0
    last_used: float = 0.0
    
    def update_metrics(self, metrics: PerformanceMetrics, model_metrics: List[ModelPerformanceMetrics]):
        """Update profile with new performance data."""
        self.total_queries += 1
        if not metrics.error:
            self.successful_queries += 1
        
        # Update latency statistics
        if self.total_queries == 1:
            self.average_latency_ms = metrics.total_time_ms
            self.first_used = metrics.timestamp
        else:
            # Running average
            self.average_latency_ms = (
                (self.average_latency_ms * (self.total_queries - 1) + metrics.total_time_ms) 
                / self.total_queries
            )
        
        # Update memory statistics
        self.average_memory_mb = (
            (self.average_memory_mb * (self.total_queries - 1) + metrics.memory_usage_mb) 
            / self.total_queries
        )
        self.peak_memory_mb = max(self.peak_memory_mb, metrics.memory_usage_mb)
        
        # Update model-specific latencies
        for model_metric in model_metrics:
            if model_metric.model_type == "embedding":
                self.embedding_avg_latency_ms = (
                    (self.embedding_avg_latency_ms * (self.total_queries - 1) + model_metric.operation_time_ms)
                    / self.total_queries
                )
            elif model_metric.model_type == "reranker":
                self.reranking_avg_latency_ms = (
                    (self.reranking_avg_latency_ms * (self.total_queries - 1) + model_metric.operation_time_ms)
                    / self.total_queries
                )
            elif model_metric.model_type == "generation":
                self.generation_avg_latency_ms = (
                    (self.generation_avg_latency_ms * (self.total_queries - 1) + model_metric.operation_time_ms)
                    / self.total_queries
                )
        
        # Update quality metrics
        if metrics.confidence_score:
            self.average_confidence = (
                (self.average_confidence * (self.total_queries - 1) + metrics.confidence_score)
                / self.total_queries
            )
        
        self.last_used = metrics.timestamp


class EnhancedPerformanceMonitor(PerformanceMonitor):
    """
    Enhanced performance monitoring system with model configuration integration.
    
    Extends the base PerformanceMonitor to provide model-specific tracking,
    performance warnings, and optimization recommendations based on model choices.
    """
    
    def __init__(
        self,
        model_registry: Optional[ModelRegistry] = None,
        target_latency_ms: float = 100.0,
        memory_alert_threshold_mb: float = 1000.0,
        cpu_alert_threshold: float = 80.0,
        confidence_threshold: float = 0.7,
        metrics_retention_hours: int = 24,
        enable_real_time_monitoring: bool = True
    ):
        """
        Initialize enhanced performance monitoring system.
        
        Args:
            model_registry: Registry of available models and their metadata
            target_latency_ms: Target response time in milliseconds
            memory_alert_threshold_mb: Memory usage alert threshold
            cpu_alert_threshold: CPU usage alert threshold
            confidence_threshold: Minimum confidence threshold
            metrics_retention_hours: How long to retain metrics
            enable_real_time_monitoring: Enable continuous monitoring
        """
        super().__init__(
            target_latency_ms=target_latency_ms,
            memory_alert_threshold_mb=memory_alert_threshold_mb,
            cpu_alert_threshold=cpu_alert_threshold,
            confidence_threshold=confidence_threshold,
            metrics_retention_hours=metrics_retention_hours,
            enable_real_time_monitoring=enable_real_time_monitoring
        )
        
        self.model_registry = model_registry or ModelRegistry()
        
        # Model-specific metrics storage
        self.model_metrics: deque = deque(maxlen=10000)  # Model operation metrics
        self.configuration_profiles: Dict[str, ModelConfigurationProfile] = {}  # Config performance profiles
        self.model_loading_times: Dict[str, float] = {}  # Model loading time cache
        
        # Performance comparison data
        self.configuration_comparisons: Dict[str, Dict[str, Any]] = {}
        
        # Warning and recommendation state
        self.last_warning_check = 0
        self.warning_cooldown_seconds = 300  # 5 minutes between similar warnings
        self.recent_warnings: Dict[str, float] = {}  # warning_type -> last_time
        
        # Model performance baselines
        self.performance_baselines: Dict[str, Dict[str, float]] = {}
        
        print("Enhanced performance monitoring with model configuration integration started")
    
    def track_model_operation(
        self,
        model_name: str,
        model_type: str,
        operation: str,
        operation_time_ms: float,
        memory_usage_mb: float,
        memory_delta_mb: float = 0.0,
        batch_size: Optional[int] = None,
        sequence_length: Optional[int] = None,
        tokens_processed: Optional[int] = None,
        accuracy_score: Optional[float] = None,
        confidence_score: Optional[float] = None,
        cpu_percent: float = 0.0,
        gpu_utilization: Optional[float] = None,
        error: Optional[str] = None,
        warning: Optional[str] = None
    ) -> ModelPerformanceMetrics:
        """
        Track performance metrics for a specific model operation.
        
        Args:
            model_name: Name of the model
            model_type: Type of model ("embedding", "reranker", "generation")
            operation: Operation performed ("load", "inference", "unload")
            operation_time_ms: Time taken for the operation in milliseconds
            memory_usage_mb: Current memory usage in MB
            memory_delta_mb: Change in memory usage in MB
            batch_size: Batch size used (if applicable)
            sequence_length: Sequence length processed (if applicable)
            tokens_processed: Number of tokens processed (if applicable)
            accuracy_score: Accuracy score (if available)
            confidence_score: Confidence score (if available)
            cpu_percent: CPU utilization percentage
            gpu_utilization: GPU utilization percentage (if available)
            error: Error message (if any)
            warning: Warning message (if any)
            
        Returns:
            ModelPerformanceMetrics: The recorded metrics
        """
        current_time = time.time()
        
        # Create model performance metrics
        model_metrics = ModelPerformanceMetrics(
            timestamp=current_time,
            model_name=model_name,
            model_type=model_type,
            operation=operation,
            operation_time_ms=operation_time_ms,
            memory_usage_mb=memory_usage_mb,
            memory_delta_mb=memory_delta_mb,
            batch_size=batch_size,
            sequence_length=sequence_length,
            tokens_processed=tokens_processed,
            accuracy_score=accuracy_score,
            confidence_score=confidence_score,
            cpu_percent=cpu_percent,
            gpu_utilization=gpu_utilization,
            error=error,
            warning=warning
        )
        
        # Store metrics
        self.model_metrics.append(model_metrics)
        
        # Update model loading times cache
        if operation == "load":
            self.model_loading_times[model_name] = operation_time_ms
        
        # Check for model-specific alerts
        self._check_model_alerts(model_metrics)
        
        return model_metrics
    
    def track_configuration_performance(
        self,
        config: ModelConfiguration,
        query: str,
        query_response: QueryResponse,
        llm_response: Optional[LLMResponse] = None,
        model_metrics: Optional[List[ModelPerformanceMetrics]] = None
    ) -> PerformanceMetrics:
        """
        Track performance metrics for a specific model configuration.
        
        Args:
            config: Model configuration used
            query: Original query
            query_response: Response from query processing
            llm_response: Optional LLM response
            model_metrics: Optional list of model-specific metrics
            
        Returns:
            PerformanceMetrics: Comprehensive performance metrics
        """
        # Track base performance metrics
        base_metrics = self.track_query_performance(
            query, query_response, llm_response, fast_mode=False
        )
        
        # Generate configuration hash for tracking
        config_hash = self._generate_config_hash(config)
        
        # Get or create configuration profile
        if config_hash not in self.configuration_profiles:
            self.configuration_profiles[config_hash] = ModelConfigurationProfile(
                config_hash=config_hash,
                embedding_model=config.embedding_model,
                reranker_model=config.reranker_model,
                generation_model=config.lm_studio_model,
                first_used=time.time()
            )
        
        profile = self.configuration_profiles[config_hash]
        
        # Update profile with new metrics
        if model_metrics:
            profile.update_metrics(base_metrics, model_metrics)
        else:
            profile.update_metrics(base_metrics, [])
        
        # Check for configuration-specific warnings
        self._check_configuration_warnings(config, profile, base_metrics)
        
        # Update performance comparisons
        self._update_configuration_comparisons(config_hash, profile)
        
        return base_metrics
    
    def _generate_config_hash(self, config: ModelConfiguration) -> str:
        """Generate a hash for the model configuration."""
        config_str = f"{config.embedding_model}|{config.reranker_model}|{config.lm_studio_model}"
        return str(hash(config_str))
    
    def _check_model_alerts(self, metrics: ModelPerformanceMetrics):
        """Check model metrics against alert thresholds."""
        current_time = time.time()
        
        # Model loading time alerts
        if metrics.operation == "load" and metrics.operation_time_ms > 5000:  # 5 seconds
            severity = "high" if metrics.operation_time_ms > 10000 else "medium"
            self._create_alert(
                alert_type="model_loading_slow",
                severity=severity,
                message=f"Slow model loading: {metrics.model_name} took {metrics.operation_time_ms:.1f}ms",
                metric_value=metrics.operation_time_ms,
                threshold=5000.0
            )
        
        # Model inference time alerts
        if metrics.operation == "inference":
            model_info = self.model_registry.get_model(metrics.model_type, metrics.model_name)
            if model_info and model_info.avg_latency_ms:
                expected_latency = model_info.avg_latency_ms
                if metrics.operation_time_ms > expected_latency * 2:  # 2x expected
                    self._create_alert(
                        alert_type="model_inference_slow",
                        severity="medium",
                        message=f"Slow model inference: {metrics.model_name} took {metrics.operation_time_ms:.1f}ms (expected ~{expected_latency:.1f}ms)",
                        metric_value=metrics.operation_time_ms,
                        threshold=expected_latency * 2
                    )
        
        # Memory usage alerts
        if metrics.memory_delta_mb > 100:  # More than 100MB increase
            self._create_alert(
                alert_type="model_memory_spike",
                severity="medium",
                message=f"Model memory spike: {metrics.model_name} increased memory by {metrics.memory_delta_mb:.1f}MB",
                metric_value=metrics.memory_delta_mb,
                threshold=100.0
            )
        
        # Error alerts
        if metrics.error:
            self._create_alert(
                alert_type="model_error",
                severity="high",
                message=f"Model error: {metrics.model_name} - {metrics.error}",
                metric_value=0.0,
                threshold=0.0
            )
    
    def _check_configuration_warnings(
        self,
        config: ModelConfiguration,
        profile: ModelConfigurationProfile,
        metrics: PerformanceMetrics
    ):
        """Check configuration for performance warnings."""
        current_time = time.time()
        
        # Skip if we've warned about this recently
        warning_key = f"config_{profile.config_hash}"
        if warning_key in self.recent_warnings:
            if current_time - self.recent_warnings[warning_key] < self.warning_cooldown_seconds:
                return
        
        warnings_generated = []
        
        # Check if configuration exceeds target latency
        if profile.average_latency_ms > config.performance_target_ms:
            warning_msg = (
                f"Configuration exceeds target latency: {profile.average_latency_ms:.1f}ms "
                f"(target: {config.performance_target_ms:.1f}ms)"
            )
            warnings_generated.append(warning_msg)
            profile.performance_warnings.append(warning_msg)
        
        # Check memory usage against limits
        if profile.peak_memory_mb > config.memory_limit_mb:
            warning_msg = (
                f"Configuration exceeds memory limit: {profile.peak_memory_mb:.1f}MB "
                f"(limit: {config.memory_limit_mb}MB)"
            )
            warnings_generated.append(warning_msg)
            profile.performance_warnings.append(warning_msg)
        
        # Check for large model combinations
        embedding_info = self.model_registry.get_model("embedding", config.embedding_model)
        reranker_info = self.model_registry.get_model("reranker", config.reranker_model)
        generation_info = self.model_registry.get_model("generation", config.lm_studio_model)
        
        large_models = []
        if embedding_info and embedding_info.size.value == "large":
            large_models.append(f"embedding ({config.embedding_model})")
        if reranker_info and reranker_info.size.value == "large":
            large_models.append(f"reranker ({config.reranker_model})")
        if generation_info and generation_info.size.value == "large":
            large_models.append(f"generation ({config.lm_studio_model})")
        
        if len(large_models) > 1:
            warning_msg = (
                f"Multiple large models detected: {', '.join(large_models)}. "
                f"This may impact performance significantly."
            )
            warnings_generated.append(warning_msg)
            profile.performance_warnings.append(warning_msg)
        
        # Generate optimization recommendations
        recommendations = self._generate_optimization_recommendations(config, profile)
        profile.optimization_recommendations.extend(recommendations)
        
        # Display warnings if enabled and new warnings were generated
        if config.enable_performance_warnings and warnings_generated:
            print(f"Performance Warnings for Configuration:")
            for warning in warnings_generated:
                print(f"   • {warning}")
            
            if recommendations:
                print(f"Optimization Recommendations:")
                for rec in recommendations:
                    print(f"   • {rec}")
            
            self.recent_warnings[warning_key] = current_time
    
    def _generate_optimization_recommendations(
        self,
        config: ModelConfiguration,
        profile: ModelConfigurationProfile
    ) -> List[str]:
        """Generate optimization recommendations based on performance data."""
        recommendations = []
        
        # Recommend faster models if latency is high
        if profile.average_latency_ms > config.performance_target_ms * 1.5:
            # Check for faster embedding models
            if profile.embedding_avg_latency_ms > 50:  # 50ms threshold
                faster_embedding = self.model_registry.get_fastest_models("embedding", limit=1)
                if faster_embedding and faster_embedding[0].name != config.embedding_model:
                    recommendations.append(
                        f"Consider switching to faster embedding model: {faster_embedding[0].name} "
                        f"(~{faster_embedding[0].avg_latency_ms:.1f}ms vs current ~{profile.embedding_avg_latency_ms:.1f}ms)"
                    )
            
            # Check for faster reranking models
            if profile.reranking_avg_latency_ms > 20:  # 20ms threshold
                faster_reranker = self.model_registry.get_fastest_models("reranker", limit=1)
                if faster_reranker and faster_reranker[0].name != config.reranker_model:
                    recommendations.append(
                        f"Consider switching to faster reranking model: {faster_reranker[0].name} "
                        f"(~{faster_reranker[0].avg_latency_ms:.1f}ms vs current ~{profile.reranking_avg_latency_ms:.1f}ms)"
                    )
        
        # Recommend smaller models if memory usage is high
        if profile.peak_memory_mb > config.memory_limit_mb * 0.8:  # 80% of limit
            smaller_embedding = self.model_registry.get_smallest_models("embedding", limit=1)
            if smaller_embedding and smaller_embedding[0].name != config.embedding_model:
                current_embedding = self.model_registry.get_model("embedding", config.embedding_model)
                if current_embedding and smaller_embedding[0].memory_mb < current_embedding.memory_mb:
                    recommendations.append(
                        f"Consider switching to smaller embedding model: {smaller_embedding[0].name} "
                        f"({smaller_embedding[0].memory_mb}MB vs current {current_embedding.memory_mb}MB)"
                    )
        
        # Recommend configuration adjustments
        if profile.average_latency_ms > config.performance_target_ms:
            recommendations.append(
                f"Consider increasing performance_target_ms to {profile.average_latency_ms * 1.1:.0f}ms "
                f"to match actual performance"
            )
        
        return recommendations
    
    def _update_configuration_comparisons(self, config_hash: str, profile: ModelConfigurationProfile):
        """Update performance comparisons between configurations."""
        if config_hash not in self.configuration_comparisons:
            self.configuration_comparisons[config_hash] = {
                "profile": profile,
                "rank_latency": 0,
                "rank_memory": 0,
                "rank_quality": 0,
                "overall_score": 0.0
            }
        
        # Update rankings when we have multiple configurations
        if len(self.configuration_profiles) > 1:
            self._recalculate_configuration_rankings()
    
    def _recalculate_configuration_rankings(self):
        """Recalculate rankings for all configurations."""
        profiles = list(self.configuration_profiles.values())
        
        # Sort by different metrics
        latency_sorted = sorted(profiles, key=lambda p: p.average_latency_ms)
        memory_sorted = sorted(profiles, key=lambda p: p.peak_memory_mb)
        quality_sorted = sorted(profiles, key=lambda p: p.average_confidence, reverse=True)
        
        # Assign rankings
        for i, profile in enumerate(latency_sorted):
            self.configuration_comparisons[profile.config_hash]["rank_latency"] = i + 1
        
        for i, profile in enumerate(memory_sorted):
            self.configuration_comparisons[profile.config_hash]["rank_memory"] = i + 1
        
        for i, profile in enumerate(quality_sorted):
            self.configuration_comparisons[profile.config_hash]["rank_quality"] = i + 1
        
        # Calculate overall scores
        for config_hash, comparison in self.configuration_comparisons.items():
            # Lower ranks are better for latency and memory, higher for quality
            latency_score = (len(profiles) - comparison["rank_latency"] + 1) / len(profiles)
            memory_score = (len(profiles) - comparison["rank_memory"] + 1) / len(profiles)
            quality_score = comparison["rank_quality"] / len(profiles)
            
            # Weighted overall score (latency 40%, memory 30%, quality 30%)
            comparison["overall_score"] = (
                latency_score * 0.4 + memory_score * 0.3 + quality_score * 0.3
            )
    
    def get_model_performance_summary(self, hours: int = 1) -> Dict[str, Any]:
        """
        Get model-specific performance summary.
        
        Args:
            hours: Number of hours to analyze
            
        Returns:
            Dict: Model performance summary
        """
        cutoff_time = time.time() - (hours * 3600)
        recent_model_metrics = [m for m in self.model_metrics if m.timestamp >= cutoff_time]
        
        if not recent_model_metrics:
            return {
                "period_hours": hours,
                "total_operations": 0,
                "message": "No model operations in the specified period"
            }
        
        # Group metrics by model and operation type
        model_stats = defaultdict(lambda: defaultdict(list))
        for metric in recent_model_metrics:
            model_stats[metric.model_name][metric.operation].append(metric)
        
        # Calculate statistics for each model
        model_summaries = {}
        for model_name, operations in model_stats.items():
            model_summary = {
                "model_name": model_name,
                "total_operations": sum(len(ops) for ops in operations.values()),
                "operations": {}
            }
            
            for operation, metrics in operations.items():
                operation_times = [m.operation_time_ms for m in metrics]
                memory_usage = [m.memory_usage_mb for m in metrics]
                errors = [m for m in metrics if m.error]
                
                model_summary["operations"][operation] = {
                    "count": len(metrics),
                    "average_time_ms": statistics.mean(operation_times),
                    "median_time_ms": statistics.median(operation_times),
                    "max_time_ms": max(operation_times),
                    "min_time_ms": min(operation_times),
                    "average_memory_mb": statistics.mean(memory_usage),
                    "peak_memory_mb": max(memory_usage),
                    "error_count": len(errors),
                    "success_rate": (len(metrics) - len(errors)) / len(metrics)
                }
            
            model_summaries[model_name] = model_summary
        
        return {
            "period_hours": hours,
            "timestamp": time.time(),
            "total_operations": len(recent_model_metrics),
            "unique_models": len(model_summaries),
            "model_summaries": model_summaries,
            "performance_alerts": self._get_recent_alerts(hours)
        }
    
    def get_configuration_comparison(self) -> Dict[str, Any]:
        """
        Get performance comparison between different model configurations.
        
        Returns:
            Dict: Configuration comparison data
        """
        if len(self.configuration_profiles) < 2:
            return {
                "message": "Need at least 2 configurations for comparison",
                "configurations_tracked": len(self.configuration_profiles)
            }
        
        # Ensure rankings are up to date
        self._recalculate_configuration_rankings()
        
        # Prepare comparison data
        comparisons = []
        for config_hash, profile in self.configuration_profiles.items():
            comparison_data = self.configuration_comparisons[config_hash]
            
            comparisons.append({
                "config_hash": config_hash,
                "embedding_model": profile.embedding_model,
                "reranker_model": profile.reranker_model,
                "generation_model": profile.generation_model,
                "total_queries": profile.total_queries,
                "success_rate": profile.successful_queries / profile.total_queries if profile.total_queries > 0 else 0,
                "average_latency_ms": profile.average_latency_ms,
                "peak_memory_mb": profile.peak_memory_mb,
                "average_confidence": profile.average_confidence,
                "rank_latency": comparison_data["rank_latency"],
                "rank_memory": comparison_data["rank_memory"],
                "rank_quality": comparison_data["rank_quality"],
                "overall_score": comparison_data["overall_score"],
                "performance_warnings": len(profile.performance_warnings),
                "optimization_recommendations": len(profile.optimization_recommendations)
            })
        
        # Sort by overall score (best first)
        comparisons.sort(key=lambda x: x["overall_score"], reverse=True)
        
        # Find best configuration for each metric
        best_latency = min(comparisons, key=lambda x: x["average_latency_ms"])
        best_memory = min(comparisons, key=lambda x: x["peak_memory_mb"])
        best_quality = max(comparisons, key=lambda x: x["average_confidence"])
        best_overall = comparisons[0]  # Already sorted by overall score
        
        return {
            "timestamp": time.time(),
            "total_configurations": len(comparisons),
            "comparisons": comparisons,
            "best_performers": {
                "latency": {
                    "config_hash": best_latency["config_hash"],
                    "models": f"{best_latency['embedding_model']} + {best_latency['reranker_model']} + {best_latency['generation_model']}",
                    "average_latency_ms": best_latency["average_latency_ms"]
                },
                "memory": {
                    "config_hash": best_memory["config_hash"],
                    "models": f"{best_memory['embedding_model']} + {best_memory['reranker_model']} + {best_memory['generation_model']}",
                    "peak_memory_mb": best_memory["peak_memory_mb"]
                },
                "quality": {
                    "config_hash": best_quality["config_hash"],
                    "models": f"{best_quality['embedding_model']} + {best_quality['reranker_model']} + {best_quality['generation_model']}",
                    "average_confidence": best_quality["average_confidence"]
                },
                "overall": {
                    "config_hash": best_overall["config_hash"],
                    "models": f"{best_overall['embedding_model']} + {best_overall['reranker_model']} + {best_overall['generation_model']}",
                    "overall_score": best_overall["overall_score"]
                }
            }
        }
    
    def get_performance_recommendations(self, config: ModelConfiguration) -> List[str]:
        """
        Get performance recommendations based on actual usage patterns.
        
        Args:
            config: Current model configuration
            
        Returns:
            List[str]: Performance recommendations
        """
        recommendations = []
        config_hash = self._generate_config_hash(config)
        
        # Get current configuration profile
        if config_hash not in self.configuration_profiles:
            recommendations.append("No performance data available for this configuration yet. Run some queries to get recommendations.")
            return recommendations
        
        profile = self.configuration_profiles[config_hash]
        
        # Check if we have comparison data
        if len(self.configuration_profiles) > 1:
            comparison = self.get_configuration_comparison()
            current_config = next(
                (c for c in comparison["comparisons"] if c["config_hash"] == config_hash),
                None
            )
            
            if current_config:
                # Recommend better configurations if available
                if current_config["rank_latency"] > 1:
                    best_latency = comparison["best_performers"]["latency"]
                    recommendations.append(
                        f"For better latency, consider configuration: {best_latency['models']} "
                        f"({best_latency['average_latency_ms']:.1f}ms vs your {current_config['average_latency_ms']:.1f}ms)"
                    )
                
                if current_config["rank_memory"] > 1:
                    best_memory = comparison["best_performers"]["memory"]
                    recommendations.append(
                        f"For lower memory usage, consider configuration: {best_memory['models']} "
                        f"({best_memory['peak_memory_mb']:.1f}MB vs your {current_config['peak_memory_mb']:.1f}MB)"
                    )
                
                if current_config["rank_quality"] > 1:
                    best_quality = comparison["best_performers"]["quality"]
                    recommendations.append(
                        f"For better quality, consider configuration: {best_quality['models']} "
                        f"(confidence {best_quality['average_confidence']:.2f} vs your {current_config['average_confidence']:.2f})"
                    )
        
        # Add configuration-specific recommendations
        config_recommendations = self._generate_optimization_recommendations(config, profile)
        recommendations.extend(config_recommendations)
        
        # Add general recommendations based on usage patterns
        if profile.total_queries > 10:  # Only after sufficient data
            if profile.average_latency_ms > config.performance_target_ms * 2:
                recommendations.append(
                    "Consider enabling fast mode or reducing retrieval_k/rerank_k parameters for better performance"
                )
            
            if profile.successful_queries / profile.total_queries < 0.9:  # Less than 90% success rate
                recommendations.append(
                    "High error rate detected. Check model availability and system resources"
                )
            
            if profile.average_confidence < 0.6:  # Low confidence
                recommendations.append(
                    "Low confidence scores detected. Consider using higher-quality models or adjusting retrieval parameters"
                )
        
        return recommendations if recommendations else ["Current configuration appears to be performing well!"]
    
    def display_performance_warnings(self, config: ModelConfiguration):
        """
        Display performance warnings when models exceed target latency.
        
        Args:
            config: Model configuration to check
        """
        if not config.enable_performance_warnings:
            return
        
        config_hash = self._generate_config_hash(config)
        if config_hash not in self.configuration_profiles:
            return
        
        profile = self.configuration_profiles[config_hash]
        
        # Check if target latency is exceeded
        if profile.average_latency_ms > config.performance_target_ms:
            print(f"Performance Warning: Average latency ({profile.average_latency_ms:.1f}ms) exceeds target ({config.performance_target_ms:.1f}ms)")
            
            # Show breakdown
            if profile.embedding_avg_latency_ms > 0:
                print(f"   • Embedding: {profile.embedding_avg_latency_ms:.1f}ms")
            if profile.reranking_avg_latency_ms > 0:
                print(f"   • Reranking: {profile.reranking_avg_latency_ms:.1f}ms")
            if profile.generation_avg_latency_ms > 0:
                print(f"   • Generation: {profile.generation_avg_latency_ms:.1f}ms")
            
            # Show recommendations
            recommendations = self.get_performance_recommendations(config)
            if recommendations:
                print(f"Recommendations:")
                for rec in recommendations[:3]:  # Show top 3
                    print(f"   • {rec}")
    
    def cleanup_old_model_metrics(self):
        """Clean up old model metrics beyond retention period."""
        cutoff_time = time.time() - (self.metrics_retention_hours * 3600)
        
        # Clean model metrics
        while self.model_metrics and self.model_metrics[0].timestamp < cutoff_time:
            self.model_metrics.popleft()
        
        # Clean configuration profiles that haven't been used recently
        inactive_configs = []
        for config_hash, profile in self.configuration_profiles.items():
            if profile.last_used < cutoff_time:
                inactive_configs.append(config_hash)
        
        for config_hash in inactive_configs:
            del self.configuration_profiles[config_hash]
            if config_hash in self.configuration_comparisons:
                del self.configuration_comparisons[config_hash]
        
        # Clean old warnings
        old_warnings = []
        for warning_key, timestamp in self.recent_warnings.items():
            if timestamp < cutoff_time:
                old_warnings.append(warning_key)
        
        for warning_key in old_warnings:
            del self.recent_warnings[warning_key]