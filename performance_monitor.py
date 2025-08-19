#!/usr/bin/env python3
"""
Performance Monitoring and Optimization for Vintage Story RAG System

This module implements comprehensive performance monitoring with <100ms target tracking,
confidence scoring based on retrieval quality, memory usage monitoring, resource optimization,
and answer quality assessment with source attribution.

Requirements covered: 5.5, 4.5, 8.2, 8.3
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

# Import system components
from query_engine import VintageStoryQueryEngine, QueryResponse, LLMResponse
from error_handling import get_error_handler


@dataclass
class PerformanceMetrics:
    """Real-time performance metrics for a single query."""
    timestamp: float
    query: str
    query_hash: str
    response_time_ms: float
    retrieval_time_ms: float
    rerank_time_ms: float
    generation_time_ms: Optional[float]
    total_time_ms: float
    memory_usage_mb: float
    memory_delta_mb: float
    confidence_score: float
    retrieval_quality_score: float
    answer_quality_score: Optional[float]
    source_count: int
    target_achieved: bool
    fast_mode: bool
    llm_enabled: bool
    error: Optional[str] = None


@dataclass
class SystemResourceMetrics:
    """System resource usage metrics."""
    timestamp: float
    cpu_percent: float
    memory_percent: float
    memory_used_mb: float
    memory_available_mb: float
    disk_io_read_mb: float
    disk_io_write_mb: float
    network_sent_mb: float
    network_recv_mb: float
    process_memory_mb: float
    process_cpu_percent: float
    thread_count: int


@dataclass
class ConfidenceFactors:
    """Factors contributing to confidence scoring."""
    retrieval_score: float
    rerank_score: float
    source_diversity: float
    keyword_coverage: float
    response_completeness: float
    system_health: float
    overall_confidence: float


@dataclass
class PerformanceAlert:
    """Performance alert for monitoring thresholds."""
    timestamp: float
    alert_type: str
    severity: str  # "low", "medium", "high", "critical"
    message: str
    metric_value: float
    threshold: float
    query: Optional[str] = None


class PerformanceMonitor:
    """
    Comprehensive performance monitoring system with real-time tracking,
    optimization recommendations, and quality assessment.
    """
    
    def __init__(
        self,
        target_latency_ms: float = 100.0,
        memory_alert_threshold_mb: float = 1000.0,
        cpu_alert_threshold: float = 80.0,
        confidence_threshold: float = 0.7,
        metrics_retention_hours: int = 24,
        enable_real_time_monitoring: bool = True
    ):
        """
        Initialize performance monitoring system.
        
        Args:
            target_latency_ms: Target response time in milliseconds
            memory_alert_threshold_mb: Memory usage alert threshold
            cpu_alert_threshold: CPU usage alert threshold
            confidence_threshold: Minimum confidence threshold
            metrics_retention_hours: How long to retain metrics
            enable_real_time_monitoring: Enable continuous monitoring
        """
        self.target_latency_ms = target_latency_ms
        self.memory_alert_threshold_mb = memory_alert_threshold_mb
        self.cpu_alert_threshold = cpu_alert_threshold
        self.confidence_threshold = confidence_threshold
        self.metrics_retention_hours = metrics_retention_hours
        self.enable_real_time_monitoring = enable_real_time_monitoring
        
        # Metrics storage (thread-safe collections)
        self.query_metrics: deque = deque(maxlen=10000)  # Last 10k queries
        self.system_metrics: deque = deque(maxlen=1440)  # 24 hours at 1-minute intervals
        self.performance_alerts: deque = deque(maxlen=1000)  # Last 1k alerts
        
        # Real-time statistics
        self.stats_lock = threading.Lock()
        self.current_stats = {
            "total_queries": 0,
            "queries_under_target": 0,
            "average_response_time_ms": 0.0,
            "average_confidence": 0.0,
            "memory_usage_trend": [],
            "performance_score": 0.0
        }
        
        # System monitoring
        self.process = psutil.Process(os.getpid())
        self.system_monitor_thread = None
        self.monitoring_active = False
        
        # Performance optimization state
        self.optimization_recommendations = []
        self.last_optimization_check = 0
        
        # Start system monitoring if enabled
        if self.enable_real_time_monitoring:
            self.start_system_monitoring()
    
    def start_system_monitoring(self):
        """Start background system resource monitoring."""
        if self.system_monitor_thread and self.system_monitor_thread.is_alive():
            return
        
        self.monitoring_active = True
        self.system_monitor_thread = threading.Thread(
            target=self._system_monitoring_loop,
            daemon=True
        )
        self.system_monitor_thread.start()
        print("🔍 Performance monitoring started")
    
    def stop_system_monitoring(self):
        """Stop background system resource monitoring."""
        self.monitoring_active = False
        if self.system_monitor_thread:
            self.system_monitor_thread.join(timeout=5)
        print("⏹️ Performance monitoring stopped")
    
    def _system_monitoring_loop(self):
        """Background loop for system resource monitoring."""
        last_disk_io = psutil.disk_io_counters()
        last_network_io = psutil.net_io_counters()
        
        while self.monitoring_active:
            try:
                # Collect system metrics
                cpu_percent = psutil.cpu_percent(interval=1)
                memory = psutil.virtual_memory()
                
                # Disk I/O delta
                current_disk_io = psutil.disk_io_counters()
                disk_read_mb = (current_disk_io.read_bytes - last_disk_io.read_bytes) / 1024 / 1024
                disk_write_mb = (current_disk_io.write_bytes - last_disk_io.write_bytes) / 1024 / 1024
                last_disk_io = current_disk_io
                
                # Network I/O delta
                current_network_io = psutil.net_io_counters()
                network_sent_mb = (current_network_io.bytes_sent - last_network_io.bytes_sent) / 1024 / 1024
                network_recv_mb = (current_network_io.bytes_recv - last_network_io.bytes_recv) / 1024 / 1024
                last_network_io = current_network_io
                
                # Process-specific metrics
                process_memory = self.process.memory_info().rss / 1024 / 1024
                process_cpu = self.process.cpu_percent()
                thread_count = self.process.num_threads()
                
                # Create system metrics record
                system_metrics = SystemResourceMetrics(
                    timestamp=time.time(),
                    cpu_percent=cpu_percent,
                    memory_percent=memory.percent,
                    memory_used_mb=memory.used / 1024 / 1024,
                    memory_available_mb=memory.available / 1024 / 1024,
                    disk_io_read_mb=disk_read_mb,
                    disk_io_write_mb=disk_write_mb,
                    network_sent_mb=network_sent_mb,
                    network_recv_mb=network_recv_mb,
                    process_memory_mb=process_memory,
                    process_cpu_percent=process_cpu,
                    thread_count=thread_count
                )
                
                # Store metrics
                self.system_metrics.append(system_metrics)
                
                # Check for alerts
                self._check_system_alerts(system_metrics)
                
                # Clean old metrics
                self._cleanup_old_metrics()
                
            except Exception as e:
                print(f"⚠️ System monitoring error: {e}")
            
            # Sleep for 60 seconds between samples
            for _ in range(60):
                if not self.monitoring_active:
                    break
                time.sleep(1)
    
    def _check_system_alerts(self, metrics: SystemResourceMetrics):
        """Check system metrics against alert thresholds."""
        current_time = time.time()
        
        # Memory alerts
        if metrics.process_memory_mb > self.memory_alert_threshold_mb:
            self._create_alert(
                alert_type="memory_high",
                severity="high",
                message=f"Process memory usage high: {metrics.process_memory_mb:.1f}MB",
                metric_value=metrics.process_memory_mb,
                threshold=self.memory_alert_threshold_mb
            )
        
        # CPU alerts
        if metrics.process_cpu_percent > self.cpu_alert_threshold:
            self._create_alert(
                alert_type="cpu_high",
                severity="medium",
                message=f"Process CPU usage high: {metrics.process_cpu_percent:.1f}%",
                metric_value=metrics.process_cpu_percent,
                threshold=self.cpu_alert_threshold
            )
        
        # System memory alerts
        if metrics.memory_percent > 90:
            self._create_alert(
                alert_type="system_memory_critical",
                severity="critical",
                message=f"System memory usage critical: {metrics.memory_percent:.1f}%",
                metric_value=metrics.memory_percent,
                threshold=90.0
            )
    
    def _create_alert(self, alert_type: str, severity: str, message: str, 
                     metric_value: float, threshold: float, query: Optional[str] = None):
        """Create a performance alert."""
        alert = PerformanceAlert(
            timestamp=time.time(),
            alert_type=alert_type,
            severity=severity,
            message=message,
            metric_value=metric_value,
            threshold=threshold,
            query=query
        )
        
        self.performance_alerts.append(alert)
        
        # Print critical alerts immediately
        if severity == "critical":
            print(f"🚨 CRITICAL ALERT: {message}")
    
    def _cleanup_old_metrics(self):
        """Remove metrics older than retention period."""
        cutoff_time = time.time() - (self.metrics_retention_hours * 3600)
        
        # Clean query metrics
        while self.query_metrics and self.query_metrics[0].timestamp < cutoff_time:
            self.query_metrics.popleft()
        
        # Clean system metrics
        while self.system_metrics and self.system_metrics[0].timestamp < cutoff_time:
            self.system_metrics.popleft()
        
        # Clean alerts
        alert_cutoff = time.time() - (7 * 24 * 3600)  # Keep alerts for 7 days
        while self.performance_alerts and self.performance_alerts[0].timestamp < alert_cutoff:
            self.performance_alerts.popleft()
    
    def calculate_confidence_score(self, query_response: QueryResponse) -> Tuple[float, ConfidenceFactors]:
        """
        Calculate comprehensive confidence score based on retrieval quality.
        
        Args:
            query_response: Response from query processing
            
        Returns:
            Tuple of (confidence_score, confidence_factors)
        """
        factors = ConfidenceFactors(
            retrieval_score=0.0,
            rerank_score=0.0,
            source_diversity=0.0,
            keyword_coverage=0.0,
            response_completeness=0.0,
            system_health=0.0,
            overall_confidence=0.0
        )
        
        if not query_response.results:
            return 0.0, factors
        
        # 1. Retrieval quality score (based on similarity scores)
        similarity_scores = [r.similarity_score for r in query_response.results]
        factors.retrieval_score = statistics.mean(similarity_scores) if similarity_scores else 0.0
        
        # 2. Reranking score (if available)
        rerank_scores = [r.rerank_score for r in query_response.results if r.rerank_score is not None]
        if rerank_scores:
            # Normalize rerank scores to 0-1 range (assuming they're typically -5 to +5)
            normalized_rerank = [(score + 5) / 10 for score in rerank_scores]
            factors.rerank_score = statistics.mean(normalized_rerank)
        else:
            factors.rerank_score = factors.retrieval_score  # Fallback to similarity
        
        # 3. Source diversity (different articles/sources)
        unique_sources = set(r.title for r in query_response.results)
        factors.source_diversity = min(1.0, len(unique_sources) / len(query_response.results))
        
        # 4. Keyword coverage (estimate based on query expansion)
        query_words = set(query_response.query.lower().split())
        expanded_words = set(query_response.expanded_query.lower().split())
        expansion_ratio = len(expanded_words) / len(query_words) if query_words else 1.0
        factors.keyword_coverage = min(1.0, expansion_ratio / 2.0)  # Normalize expansion ratio
        
        # 5. Response completeness (based on result count and text length)
        result_count_score = min(1.0, len(query_response.results) / 5.0)  # Optimal around 5 results
        avg_text_length = statistics.mean([len(r.text) for r in query_response.results])
        text_length_score = min(1.0, avg_text_length / 500.0)  # Optimal around 500 chars
        factors.response_completeness = (result_count_score + text_length_score) / 2.0
        
        # 6. System health score
        factors.system_health = self._calculate_system_health_score()
        
        # Calculate overall confidence (weighted average)
        weights = {
            'retrieval_score': 0.25,
            'rerank_score': 0.25,
            'source_diversity': 0.15,
            'keyword_coverage': 0.15,
            'response_completeness': 0.10,
            'system_health': 0.10
        }
        
        factors.overall_confidence = sum(
            getattr(factors, factor) * weight 
            for factor, weight in weights.items()
        )
        
        return factors.overall_confidence, factors
    
    def _calculate_system_health_score(self) -> float:
        """Calculate system health score based on recent metrics."""
        if not self.system_metrics:
            return 0.5  # Neutral score if no metrics
        
        recent_metrics = list(self.system_metrics)[-10:]  # Last 10 samples
        
        # CPU health (lower is better)
        avg_cpu = statistics.mean([m.process_cpu_percent for m in recent_metrics])
        cpu_health = max(0.0, 1.0 - (avg_cpu / 100.0))
        
        # Memory health (lower is better)
        avg_memory_percent = statistics.mean([m.memory_percent for m in recent_metrics])
        memory_health = max(0.0, 1.0 - (avg_memory_percent / 100.0))
        
        # Overall system health
        return (cpu_health + memory_health) / 2.0
    
    def calculate_answer_quality_score(self, query: str, answer: str, sources: List[Dict]) -> float:
        """
        Calculate answer quality score based on content analysis.
        
        Args:
            query: Original query
            answer: Generated answer
            sources: Source information
            
        Returns:
            Quality score (0.0 to 1.0)
        """
        if not answer or not answer.strip():
            return 0.0
        
        score_components = []
        
        # 1. Length appropriateness (50-1000 characters optimal)
        length = len(answer.strip())
        if 50 <= length <= 1000:
            length_score = 1.0
        elif length < 50:
            length_score = length / 50.0
        else:
            length_score = max(0.3, 1.0 - (length - 1000) / 1000.0)
        score_components.append(length_score)
        
        # 2. Query relevance (word overlap)
        query_words = set(query.lower().split())
        answer_words = set(answer.lower().split())
        common_words = query_words.intersection(answer_words)
        relevance_score = len(common_words) / len(query_words) if query_words else 0.0
        score_components.append(min(1.0, relevance_score))
        
        # 3. Source attribution (presence of source references)
        source_score = min(1.0, len(sources) / 3.0) if sources else 0.0
        score_components.append(source_score)
        
        # 4. Content structure (presence of explanatory elements)
        structure_indicators = [
            "because", "due to", "therefore", "however", "first", "second", 
            "step", "process", "method", "way", "how", "what", "where"
        ]
        structure_count = sum(1 for indicator in structure_indicators if indicator in answer.lower())
        structure_score = min(1.0, structure_count / 5.0)
        score_components.append(structure_score)
        
        # 5. Completeness (no obvious truncation or errors)
        completeness_score = 1.0
        if answer.endswith("...") or "ERROR" in answer.upper():
            completeness_score = 0.3
        elif len(answer) < 30:
            completeness_score = 0.5
        score_components.append(completeness_score)
        
        # Calculate weighted average
        weights = [0.2, 0.3, 0.2, 0.15, 0.15]  # Emphasize relevance and length
        return sum(score * weight for score, weight in zip(score_components, weights))
    
    def track_query_performance(self, query: str, query_response: QueryResponse, 
                              llm_response: Optional[LLMResponse] = None,
                              fast_mode: bool = False) -> PerformanceMetrics:
        """
        Track performance metrics for a single query.
        
        Args:
            query: Original query
            query_response: Response from query processing
            llm_response: Optional LLM response
            fast_mode: Whether fast mode was used
            
        Returns:
            PerformanceMetrics: Comprehensive performance metrics
        """
        current_time = time.time()
        
        # Calculate memory usage
        current_memory = self.process.memory_info().rss / 1024 / 1024
        baseline_memory = self.system_metrics[-1].process_memory_mb if self.system_metrics else current_memory
        memory_delta = current_memory - baseline_memory
        
        # Calculate confidence score
        confidence_score, confidence_factors = self.calculate_confidence_score(query_response)
        
        # Calculate answer quality if LLM response available
        answer_quality_score = None
        if llm_response:
            answer_quality_score = self.calculate_answer_quality_score(
                query, llm_response.answer, llm_response.sources
            )
        
        # Create query hash for deduplication
        query_hash = str(hash(query.lower().strip()))
        
        # Create performance metrics
        metrics = PerformanceMetrics(
            timestamp=current_time,
            query=query,
            query_hash=query_hash,
            response_time_ms=query_response.total_time * 1000,
            retrieval_time_ms=query_response.retrieval_time * 1000,
            rerank_time_ms=query_response.rerank_time * 1000,
            generation_time_ms=llm_response.generation_time * 1000 if llm_response else None,
            total_time_ms=query_response.total_time * 1000 + (llm_response.generation_time * 1000 if llm_response else 0),
            memory_usage_mb=current_memory,
            memory_delta_mb=memory_delta,
            confidence_score=confidence_score,
            retrieval_quality_score=confidence_factors.retrieval_score,
            answer_quality_score=answer_quality_score,
            source_count=len(query_response.results),
            target_achieved=query_response.total_time * 1000 <= self.target_latency_ms,
            fast_mode=fast_mode,
            llm_enabled=llm_response is not None,
            error=llm_response.error if llm_response else None
        )
        
        # Store metrics
        self.query_metrics.append(metrics)
        
        # Update real-time statistics
        self._update_real_time_stats(metrics)
        
        # Check for performance alerts
        self._check_query_alerts(metrics)
        
        return metrics
    
    def _update_real_time_stats(self, metrics: PerformanceMetrics):
        """Update real-time performance statistics."""
        with self.stats_lock:
            self.current_stats["total_queries"] += 1
            
            if metrics.target_achieved:
                self.current_stats["queries_under_target"] += 1
            
            # Update running averages
            total_queries = self.current_stats["total_queries"]
            
            # Response time average
            old_avg_time = self.current_stats["average_response_time_ms"]
            self.current_stats["average_response_time_ms"] = (
                (old_avg_time * (total_queries - 1) + metrics.total_time_ms) / total_queries
            )
            
            # Confidence average
            old_avg_confidence = self.current_stats["average_confidence"]
            self.current_stats["average_confidence"] = (
                (old_avg_confidence * (total_queries - 1) + metrics.confidence_score) / total_queries
            )
            
            # Memory usage trend (keep last 100 samples)
            self.current_stats["memory_usage_trend"].append(metrics.memory_usage_mb)
            if len(self.current_stats["memory_usage_trend"]) > 100:
                self.current_stats["memory_usage_trend"].pop(0)
            
            # Performance score (percentage of queries under target)
            self.current_stats["performance_score"] = (
                self.current_stats["queries_under_target"] / total_queries
            )
    
    def _check_query_alerts(self, metrics: PerformanceMetrics):
        """Check query metrics against alert thresholds."""
        # Latency alerts
        if not metrics.target_achieved:
            severity = "high" if metrics.total_time_ms > self.target_latency_ms * 2 else "medium"
            self._create_alert(
                alert_type="latency_high",
                severity=severity,
                message=f"Query exceeded target latency: {metrics.total_time_ms:.1f}ms",
                metric_value=metrics.total_time_ms,
                threshold=self.target_latency_ms,
                query=metrics.query[:50] + "..." if len(metrics.query) > 50 else metrics.query
            )
        
        # Confidence alerts
        if metrics.confidence_score < self.confidence_threshold:
            self._create_alert(
                alert_type="confidence_low",
                severity="medium",
                message=f"Low confidence query: {metrics.confidence_score:.2f}",
                metric_value=metrics.confidence_score,
                threshold=self.confidence_threshold,
                query=metrics.query[:50] + "..." if len(metrics.query) > 50 else metrics.query
            )
        
        # Memory delta alerts
        if metrics.memory_delta_mb > 50:  # More than 50MB increase
            self._create_alert(
                alert_type="memory_spike",
                severity="medium",
                message=f"Memory spike detected: +{metrics.memory_delta_mb:.1f}MB",
                metric_value=metrics.memory_delta_mb,
                threshold=50.0,
                query=metrics.query[:50] + "..." if len(metrics.query) > 50 else metrics.query
            )
    
    def get_performance_summary(self, hours: int = 1) -> Dict[str, Any]:
        """
        Get performance summary for the specified time period.
        
        Args:
            hours: Number of hours to analyze
            
        Returns:
            Dict: Performance summary statistics
        """
        cutoff_time = time.time() - (hours * 3600)
        recent_metrics = [m for m in self.query_metrics if m.timestamp >= cutoff_time]
        
        if not recent_metrics:
            return {
                "period_hours": hours,
                "total_queries": 0,
                "message": "No queries in the specified period"
            }
        
        # Calculate statistics
        response_times = [m.total_time_ms for m in recent_metrics]
        confidence_scores = [m.confidence_score for m in recent_metrics]
        memory_usage = [m.memory_usage_mb for m in recent_metrics]
        
        queries_under_target = len([m for m in recent_metrics if m.target_achieved])
        successful_queries = len([m for m in recent_metrics if not m.error])
        
        # Get recent system metrics
        recent_system_metrics = [m for m in self.system_metrics if m.timestamp >= cutoff_time]
        
        summary = {
            "period_hours": hours,
            "timestamp": time.time(),
            "query_performance": {
                "total_queries": len(recent_metrics),
                "successful_queries": successful_queries,
                "success_rate": successful_queries / len(recent_metrics),
                "queries_under_target": queries_under_target,
                "target_achievement_rate": queries_under_target / len(recent_metrics),
                "average_response_time_ms": statistics.mean(response_times),
                "median_response_time_ms": statistics.median(response_times),
                "p95_response_time_ms": statistics.quantiles(response_times, n=20)[18] if len(response_times) >= 20 else max(response_times),
                "min_response_time_ms": min(response_times),
                "max_response_time_ms": max(response_times)
            },
            "confidence_metrics": {
                "average_confidence": statistics.mean(confidence_scores),
                "median_confidence": statistics.median(confidence_scores),
                "low_confidence_queries": len([s for s in confidence_scores if s < self.confidence_threshold]),
                "high_confidence_queries": len([s for s in confidence_scores if s >= 0.8])
            },
            "memory_metrics": {
                "current_usage_mb": memory_usage[-1] if memory_usage else 0,
                "average_usage_mb": statistics.mean(memory_usage),
                "peak_usage_mb": max(memory_usage),
                "memory_growth_mb": memory_usage[-1] - memory_usage[0] if len(memory_usage) > 1 else 0
            },
            "system_health": self._get_system_health_summary(recent_system_metrics),
            "performance_score": queries_under_target / len(recent_metrics),
            "alerts": self._get_recent_alerts(hours)
        }
        
        return summary
    
    def _get_system_health_summary(self, system_metrics: List[SystemResourceMetrics]) -> Dict[str, Any]:
        """Get system health summary from metrics."""
        if not system_metrics:
            return {"status": "no_data"}
        
        cpu_usage = [m.process_cpu_percent for m in system_metrics]
        memory_usage = [m.memory_percent for m in system_metrics]
        
        return {
            "status": "healthy",
            "average_cpu_percent": statistics.mean(cpu_usage),
            "peak_cpu_percent": max(cpu_usage),
            "average_memory_percent": statistics.mean(memory_usage),
            "peak_memory_percent": max(memory_usage),
            "thread_count": system_metrics[-1].thread_count
        }
    
    def _get_recent_alerts(self, hours: int) -> List[Dict[str, Any]]:
        """Get recent alerts for the specified period."""
        cutoff_time = time.time() - (hours * 3600)
        recent_alerts = [a for a in self.performance_alerts if a.timestamp >= cutoff_time]
        
        return [
            {
                "timestamp": alert.timestamp,
                "type": alert.alert_type,
                "severity": alert.severity,
                "message": alert.message,
                "metric_value": alert.metric_value,
                "threshold": alert.threshold
            }
            for alert in recent_alerts
        ]
    
    def generate_optimization_recommendations(self) -> List[str]:
        """Generate performance optimization recommendations."""
        recommendations = []
        
        if not self.query_metrics:
            return ["No query data available for optimization analysis"]
        
        recent_metrics = list(self.query_metrics)[-100:]  # Last 100 queries
        
        # Analyze response times
        response_times = [m.total_time_ms for m in recent_metrics]
        avg_response_time = statistics.mean(response_times)
        slow_queries = [m for m in recent_metrics if m.total_time_ms > self.target_latency_ms]
        
        if len(slow_queries) > len(recent_metrics) * 0.3:  # More than 30% slow
            recommendations.append(
                f"High latency detected: {len(slow_queries)}/{len(recent_metrics)} queries exceed {self.target_latency_ms}ms target. "
                f"Consider enabling fast mode or optimizing vector store."
            )
        
        # Analyze memory usage
        memory_usage = [m.memory_usage_mb for m in recent_metrics]
        if len(memory_usage) > 10:
            memory_trend = statistics.linear_regression(range(len(memory_usage)), memory_usage).slope
            if memory_trend > 1.0:  # Growing by more than 1MB per query
                recommendations.append(
                    f"Memory usage increasing: {memory_trend:.2f}MB per query. "
                    f"Check for memory leaks or consider restarting the service."
                )
        
        # Analyze confidence scores
        confidence_scores = [m.confidence_score for m in recent_metrics]
        low_confidence_rate = len([s for s in confidence_scores if s < self.confidence_threshold]) / len(confidence_scores)
        
        if low_confidence_rate > 0.4:  # More than 40% low confidence
            recommendations.append(
                f"High low-confidence rate: {low_confidence_rate:.1%} of queries. "
                f"Consider expanding knowledge base or improving query processing."
            )
        
        # Analyze reranking effectiveness
        rerank_enabled = [m for m in recent_metrics if m.rerank_time_ms > 0]
        if len(rerank_enabled) < len(recent_metrics) * 0.5:  # Less than 50% using reranking
            recommendations.append(
                "Reranking disabled for many queries. Enable reranking for better accuracy."
            )
        
        # System resource recommendations
        if self.system_metrics:
            recent_system = list(self.system_metrics)[-10:]
            avg_cpu = statistics.mean([m.process_cpu_percent for m in recent_system])
            avg_memory = statistics.mean([m.memory_percent for m in recent_system])
            
            if avg_cpu > 70:
                recommendations.append(
                    f"High CPU usage: {avg_cpu:.1f}%. Consider scaling or optimizing processing."
                )
            
            if avg_memory > 80:
                recommendations.append(
                    f"High memory usage: {avg_memory:.1f}%. Consider adding more RAM or optimizing memory usage."
                )
        
        # Fast mode recommendations
        fast_mode_queries = [m for m in recent_metrics if m.fast_mode]
        if len(fast_mode_queries) < len(recent_metrics) * 0.2:  # Less than 20% using fast mode
            slow_query_rate = len(slow_queries) / len(recent_metrics)
            if slow_query_rate > 0.2:
                recommendations.append(
                    "Consider using fast mode for better performance. "
                    f"Current slow query rate: {slow_query_rate:.1%}"
                )
        
        if not recommendations:
            recommendations.append("System performance is optimal. No recommendations at this time.")
        
        return recommendations
    
    def export_metrics(self, filepath: str, hours: int = 24) -> bool:
        """
        Export performance metrics to JSON file.
        
        Args:
            filepath: Path to export file
            hours: Number of hours of data to export
            
        Returns:
            bool: Success status
        """
        try:
            cutoff_time = time.time() - (hours * 3600)
            
            # Filter metrics by time
            query_metrics = [
                asdict(m) for m in self.query_metrics 
                if m.timestamp >= cutoff_time
            ]
            
            system_metrics = [
                asdict(m) for m in self.system_metrics 
                if m.timestamp >= cutoff_time
            ]
            
            alerts = [
                asdict(a) for a in self.performance_alerts 
                if a.timestamp >= cutoff_time
            ]
            
            # Create export data
            export_data = {
                "export_timestamp": time.time(),
                "export_period_hours": hours,
                "performance_summary": self.get_performance_summary(hours),
                "optimization_recommendations": self.generate_optimization_recommendations(),
                "query_metrics": query_metrics,
                "system_metrics": system_metrics,
                "alerts": alerts,
                "configuration": {
                    "target_latency_ms": self.target_latency_ms,
                    "memory_alert_threshold_mb": self.memory_alert_threshold_mb,
                    "cpu_alert_threshold": self.cpu_alert_threshold,
                    "confidence_threshold": self.confidence_threshold
                }
            }
            
            # Write to file
            with open(filepath, 'w') as f:
                json.dump(export_data, f, indent=2, default=str)
            
            print(f"📊 Metrics exported to {filepath}")
            return True
            
        except Exception as e:
            print(f"❌ Failed to export metrics: {e}")
            return False
    
    def print_performance_dashboard(self):
        """Print a real-time performance dashboard."""
        summary = self.get_performance_summary(hours=1)
        
        print("\n" + "="*60)
        print("🚀 PERFORMANCE DASHBOARD")
        print("="*60)
        
        # Query Performance
        qp = summary["query_performance"]
        print(f"📊 Query Performance (Last Hour):")
        print(f"  Total Queries: {qp['total_queries']}")
        print(f"  Success Rate: {qp['success_rate']:.1%}")
        print(f"  Target Achievement: {qp['target_achievement_rate']:.1%} ({qp['queries_under_target']}/{qp['total_queries']})")
        print(f"  Avg Response Time: {qp['average_response_time_ms']:.1f}ms")
        print(f"  95th Percentile: {qp['p95_response_time_ms']:.1f}ms")
        
        # Performance Status
        if qp['target_achievement_rate'] >= 0.9:
            print("  Status: 🚀 Excellent")
        elif qp['target_achievement_rate'] >= 0.7:
            print("  Status: ✅ Good")
        elif qp['target_achievement_rate'] >= 0.5:
            print("  Status: ⚠️ Acceptable")
        else:
            print("  Status: 🐌 Needs Improvement")
        
        print()
        
        # Confidence Metrics
        cm = summary["confidence_metrics"]
        print(f"🎯 Confidence Metrics:")
        print(f"  Average Confidence: {cm['average_confidence']:.2f}")
        print(f"  High Confidence Queries: {cm['high_confidence_queries']}")
        print(f"  Low Confidence Queries: {cm['low_confidence_queries']}")
        print()
        
        # Memory Metrics
        mm = summary["memory_metrics"]
        print(f"🧠 Memory Usage:")
        print(f"  Current: {mm['current_usage_mb']:.1f}MB")
        print(f"  Average: {mm['average_usage_mb']:.1f}MB")
        print(f"  Peak: {mm['peak_usage_mb']:.1f}MB")
        print(f"  Growth: {mm['memory_growth_mb']:+.1f}MB")
        print()
        
        # System Health
        sh = summary["system_health"]
        if sh.get("status") != "no_data":
            print(f"💻 System Health:")
            print(f"  CPU Usage: {sh['average_cpu_percent']:.1f}% (peak: {sh['peak_cpu_percent']:.1f}%)")
            print(f"  Memory Usage: {sh['average_memory_percent']:.1f}% (peak: {sh['peak_memory_percent']:.1f}%)")
            print(f"  Thread Count: {sh['thread_count']}")
            print()
        
        # Recent Alerts
        alerts = summary["alerts"]
        if alerts:
            print(f"🚨 Recent Alerts ({len(alerts)}):")
            for alert in alerts[-5:]:  # Show last 5 alerts
                severity_icon = {"low": "ℹ️", "medium": "⚠️", "high": "🔥", "critical": "🚨"}
                icon = severity_icon.get(alert["severity"], "⚠️")
                print(f"  {icon} {alert['message']}")
            print()
        
        # Optimization Recommendations
        recommendations = self.generate_optimization_recommendations()
        print(f"💡 Optimization Recommendations:")
        for i, rec in enumerate(recommendations[:3], 1):  # Show top 3
            print(f"  {i}. {rec}")
        
        print("="*60)
    
    def __del__(self):
        """Cleanup when monitor is destroyed."""
        if hasattr(self, 'monitoring_active'):
            self.stop_system_monitoring()


# Integration wrapper for existing query engine
class MonitoredQueryEngine:
    """
    Wrapper for VintageStoryQueryEngine with integrated performance monitoring.
    """
    
    def __init__(self, query_engine: VintageStoryQueryEngine, 
                 performance_monitor: Optional[PerformanceMonitor] = None):
        """
        Initialize monitored query engine.
        
        Args:
            query_engine: Existing query engine instance
            performance_monitor: Optional performance monitor (creates new if None)
        """
        self.query_engine = query_engine
        self.performance_monitor = performance_monitor or PerformanceMonitor()
        
        # Wrap original methods
        self._original_query = query_engine.query
        self._original_query_with_llm = query_engine.query_with_llm
        
        # Replace with monitored versions
        query_engine.query = self._monitored_query
        query_engine.query_with_llm = self._monitored_query_with_llm
    
    def _monitored_query(self, query: str, fast_mode: bool = False) -> QueryResponse:
        """Monitored version of query method."""
        response = self._original_query(query, fast_mode)
        
        # Track performance
        self.performance_monitor.track_query_performance(
            query=query,
            query_response=response,
            llm_response=None,
            fast_mode=fast_mode
        )
        
        return response
    
    def _monitored_query_with_llm(self, query: str, fast_mode: bool = False) -> LLMResponse:
        """Monitored version of query_with_llm method."""
        # Get the query response first
        query_response = self._original_query(query, fast_mode)
        
        # Generate LLM response
        context = self.query_engine.get_context_for_llm(query_response)
        llm_response = self.query_engine._generate_llm_response(query, context, query_response)
        
        # Track performance
        self.performance_monitor.track_query_performance(
            query=query,
            query_response=query_response,
            llm_response=llm_response,
            fast_mode=fast_mode
        )
        
        return llm_response
    
    def get_performance_monitor(self) -> PerformanceMonitor:
        """Get the performance monitor instance."""
        return self.performance_monitor


def main():
    """Main entry point for performance monitoring testing."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Performance monitoring for Vintage Story RAG system")
    parser.add_argument("--vector-store-dir", default="chroma_vs_wiki",
                       help="Directory containing vector store")
    parser.add_argument("--target-latency", type=float, default=100.0,
                       help="Target latency in milliseconds")
    parser.add_argument("--test-queries", type=int, default=10,
                       help="Number of test queries to run")
    parser.add_argument("--dashboard", action="store_true",
                       help="Show performance dashboard")
    parser.add_argument("--export", type=str,
                       help="Export metrics to JSON file")
    
    args = parser.parse_args()
    
    try:
        # Initialize performance monitor
        monitor = PerformanceMonitor(target_latency_ms=args.target_latency)
        
        # Initialize query engine
        from query_engine import VintageStoryQueryEngine
        query_engine = VintageStoryQueryEngine(vector_store_dir=args.vector_store_dir)
        
        # Create monitored wrapper
        monitored_engine = MonitoredQueryEngine(query_engine, monitor)
        
        if args.dashboard:
            # Show dashboard
            monitor.print_performance_dashboard()
        else:
            # Run test queries
            test_queries = [
                "How do I make steel?",
                "What animals can I domesticate?",
                "Where do I find copper ore?",
                "How do I make bread?",
                "What tools do I need for mining?"
            ]
            
            print(f"🧪 Running {args.test_queries} test queries...")
            
            for i in range(args.test_queries):
                query = test_queries[i % len(test_queries)]
                print(f"Query {i+1}: {query}")
                
                # Run query
                response = query_engine.query(query)
                print(f"  Response time: {response.total_time*1000:.1f}ms")
                print(f"  Confidence: {response.confidence}")
                print()
            
            # Show summary
            summary = monitor.get_performance_summary(hours=1)
            print("📊 Performance Summary:")
            print(f"  Queries: {summary['query_performance']['total_queries']}")
            print(f"  Avg Response Time: {summary['query_performance']['average_response_time_ms']:.1f}ms")
            print(f"  Target Achievement: {summary['query_performance']['target_achievement_rate']:.1%}")
            print(f"  Performance Score: {summary['performance_score']:.1%}")
        
        # Export metrics if requested
        if args.export:
            monitor.export_metrics(args.export)
        
        # Show optimization recommendations
        recommendations = monitor.generate_optimization_recommendations()
        print("\n💡 Optimization Recommendations:")
        for i, rec in enumerate(recommendations, 1):
            print(f"  {i}. {rec}")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())