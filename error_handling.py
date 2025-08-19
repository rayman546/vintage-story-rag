#!/usr/bin/env python3
"""
Vintage Story RAG System - Comprehensive Error Handling and Logging

This module provides centralized error handling, structured logging, and performance
monitoring for the Vintage Story RAG system. Features include:

- Structured logging with Loguru
- Performance metrics tracking
- Graceful degradation for service failures
- Input validation and timeout handling
- Vector store validation and rebuild suggestions
- LM Studio connection failure handling
"""

import os
import sys
import time
import functools
import traceback
from pathlib import Path
from typing import Dict, Any, Optional, Callable, Union, List
from dataclasses import dataclass, field
from contextlib import contextmanager
from enum import Enum

from loguru import logger
import requests
from openai import OpenAI


class ServiceStatus(Enum):
    """Service status enumeration."""
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"
    UNKNOWN = "unknown"


class ErrorSeverity(Enum):
    """Error severity levels."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class PerformanceMetrics:
    """Performance metrics tracking."""
    query_count: int = 0
    total_response_time: float = 0.0
    successful_queries: int = 0
    failed_queries: int = 0
    lm_studio_failures: int = 0
    vector_store_failures: int = 0
    timeout_errors: int = 0
    validation_errors: int = 0
    start_time: float = field(default_factory=time.time)
    
    @property
    def average_response_time(self) -> float:
        """Calculate average response time."""
        return self.total_response_time / max(self.query_count, 1)
    
    @property
    def success_rate(self) -> float:
        """Calculate success rate as percentage."""
        return (self.successful_queries / max(self.query_count, 1)) * 100
    
    @property
    def uptime_hours(self) -> float:
        """Calculate uptime in hours."""
        return (time.time() - self.start_time) / 3600


@dataclass
class ServiceHealth:
    """Service health status."""
    vector_store: ServiceStatus = ServiceStatus.UNKNOWN
    lm_studio: ServiceStatus = ServiceStatus.UNKNOWN
    embedding_model: ServiceStatus = ServiceStatus.UNKNOWN
    reranker_model: ServiceStatus = ServiceStatus.UNKNOWN
    last_check: float = field(default_factory=time.time)
    error_messages: Dict[str, str] = field(default_factory=dict)


class VintageStoryErrorHandler:
    """
    Centralized error handling and logging for the Vintage Story RAG system.
    
    Features:
    - Structured logging with performance metrics
    - Service health monitoring
    - Graceful degradation strategies
    - Input validation and sanitization
    - Timeout handling
    - Vector store validation
    """
    
    def __init__(
        self,
        log_level: str = "INFO",
        log_file: Optional[str] = "logs/vintage_story_rag.log",
        enable_performance_tracking: bool = True,
        max_log_file_size: str = "10 MB",
        log_retention: str = "7 days"
    ):
        """
        Initialize the error handler.
        
        Args:
            log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
            log_file: Path to log file (None for console only)
            enable_performance_tracking: Whether to track performance metrics
            max_log_file_size: Maximum log file size before rotation
            log_retention: How long to keep old log files
        """
        self.enable_performance_tracking = enable_performance_tracking
        self.metrics = PerformanceMetrics() if enable_performance_tracking else None
        self.service_health = ServiceHealth()
        
        # Configure Loguru logger
        self._setup_logging(log_level, log_file, max_log_file_size, log_retention)
        
        logger.info("🚀 Vintage Story RAG Error Handler initialized")
        logger.info(f"📊 Performance tracking: {'enabled' if enable_performance_tracking else 'disabled'}")
    
    def _setup_logging(
        self,
        log_level: str,
        log_file: Optional[str],
        max_log_file_size: str,
        log_retention: str
    ) -> None:
        """Setup Loguru logging configuration."""
        # Remove default handler
        logger.remove()
        
        # Console handler with colors
        logger.add(
            sys.stderr,
            level=log_level,
            format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
                   "<level>{level: <8}</level> | "
                   "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
                   "<level>{message}</level>",
            colorize=True,
            backtrace=True,
            diagnose=True
        )
        
        # File handler if specified
        if log_file:
            log_path = Path(log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            
            logger.add(
                log_file,
                level=log_level,
                format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} | {message}",
                rotation=max_log_file_size,
                retention=log_retention,
                compression="zip",
                serialize=False,  # Keep as text for easier reading
                backtrace=True,
                diagnose=True,
                enqueue=True  # Thread-safe logging
            )
            
            logger.info(f"📝 Logging to file: {log_file}")
    
    def validate_query_input(self, query: str, max_length: int = 500) -> str:
        """
        Validate and sanitize query input.
        
        Args:
            query: User query string
            max_length: Maximum allowed query length
            
        Returns:
            str: Sanitized query
            
        Raises:
            ValueError: If query is invalid
        """
        if not query or not isinstance(query, str):
            error_msg = "Query must be a non-empty string"
            logger.error(f"❌ Input validation failed: {error_msg}")
            if self.metrics:
                self.metrics.validation_errors += 1
            raise ValueError(error_msg)
        
        # Strip whitespace and normalize
        query = query.strip()
        
        if not query:
            error_msg = "Query cannot be empty or only whitespace"
            logger.error(f"❌ Input validation failed: {error_msg}")
            if self.metrics:
                self.metrics.validation_errors += 1
            raise ValueError(error_msg)
        
        if len(query) > max_length:
            error_msg = f"Query too long: {len(query)} characters (max: {max_length})"
            logger.error(f"❌ Input validation failed: {error_msg}")
            if self.metrics:
                self.metrics.validation_errors += 1
            raise ValueError(error_msg)
        
        # Basic sanitization - remove potentially problematic characters
        sanitized_query = query.replace('\x00', '').replace('\r', ' ').replace('\n', ' ')
        
        # Normalize multiple spaces
        import re
        sanitized_query = re.sub(r'\s+', ' ', sanitized_query).strip()
        
        if sanitized_query != query:
            logger.debug(f"🧹 Query sanitized: '{query}' -> '{sanitized_query}'")
        
        return sanitized_query
    
    def check_vector_store_health(self, vector_store_dir: Union[str, Path]) -> ServiceStatus:
        """
        Check vector store health and provide rebuild suggestions.
        
        Args:
            vector_store_dir: Path to vector store directory
            
        Returns:
            ServiceStatus: Health status of vector store
        """
        try:
            vector_store_path = Path(vector_store_dir)
            
            if not vector_store_path.exists():
                error_msg = f"Vector store directory not found: {vector_store_path}"
                logger.error(f"❌ Vector store check failed: {error_msg}")
                self.service_health.vector_store = ServiceStatus.UNHEALTHY
                self.service_health.error_messages["vector_store"] = error_msg
                
                # Provide rebuild suggestion
                logger.error("💡 Suggestion: Run 'python ingest.py' to create the vector store")
                return ServiceStatus.UNHEALTHY
            
            # Check for required ChromaDB files
            required_files = ["chroma.sqlite3"]
            missing_files = []
            
            for file_name in required_files:
                if not (vector_store_path / file_name).exists():
                    missing_files.append(file_name)
            
            if missing_files:
                error_msg = f"Missing vector store files: {missing_files}"
                logger.warning(f"⚠️ Vector store incomplete: {error_msg}")
                self.service_health.vector_store = ServiceStatus.DEGRADED
                self.service_health.error_messages["vector_store"] = error_msg
                
                logger.warning("💡 Suggestion: Run 'python ingest.py' to rebuild the vector store")
                return ServiceStatus.DEGRADED
            
            # Check directory size (should be non-trivial)
            total_size = sum(f.stat().st_size for f in vector_store_path.rglob('*') if f.is_file())
            if total_size < 1024 * 1024:  # Less than 1MB suggests empty/corrupted store
                error_msg = f"Vector store appears empty or corrupted (size: {total_size} bytes)"
                logger.warning(f"⚠️ Vector store issue: {error_msg}")
                self.service_health.vector_store = ServiceStatus.DEGRADED
                self.service_health.error_messages["vector_store"] = error_msg
                
                logger.warning("💡 Suggestion: Run 'python ingest.py' to rebuild the vector store")
                return ServiceStatus.DEGRADED
            
            logger.debug(f"✅ Vector store healthy: {vector_store_path} ({total_size:,} bytes)")
            self.service_health.vector_store = ServiceStatus.HEALTHY
            if "vector_store" in self.service_health.error_messages:
                del self.service_health.error_messages["vector_store"]
            
            return ServiceStatus.HEALTHY
            
        except Exception as e:
            error_msg = f"Vector store health check failed: {str(e)}"
            logger.error(f"❌ {error_msg}")
            self.service_health.vector_store = ServiceStatus.UNHEALTHY
            self.service_health.error_messages["vector_store"] = error_msg
            return ServiceStatus.UNHEALTHY
    
    def check_lm_studio_health(
        self,
        base_url: str = "http://localhost:1234/v1",
        model_name: str = "qwen3-4b-instruct",
        timeout: float = 5.0
    ) -> ServiceStatus:
        """
        Check LM Studio service health with graceful degradation.
        
        Args:
            base_url: LM Studio API base URL
            model_name: Model name to test
            timeout: Request timeout in seconds
            
        Returns:
            ServiceStatus: Health status of LM Studio service
        """
        try:
            # Test basic connectivity
            health_url = base_url.replace("/v1", "/health") if "/v1" in base_url else f"{base_url}/health"
            
            try:
                response = requests.get(health_url, timeout=timeout)
                if response.status_code != 200:
                    logger.debug(f"LM Studio health endpoint returned {response.status_code}")
            except requests.exceptions.RequestException:
                logger.debug("LM Studio health endpoint not available, testing API directly")
            
            # Test API with minimal request
            client = OpenAI(base_url=base_url, api_key="lm-studio")
            
            response = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": "test"}],
                max_tokens=1,
                temperature=0.1,
                timeout=timeout
            )
            
            if response and response.choices:
                logger.debug(f"✅ LM Studio healthy: {base_url} with model {model_name}")
                self.service_health.lm_studio = ServiceStatus.HEALTHY
                if "lm_studio" in self.service_health.error_messages:
                    del self.service_health.error_messages["lm_studio"]
                return ServiceStatus.HEALTHY
            else:
                error_msg = "LM Studio returned empty response"
                logger.warning(f"⚠️ {error_msg}")
                self.service_health.lm_studio = ServiceStatus.DEGRADED
                self.service_health.error_messages["lm_studio"] = error_msg
                return ServiceStatus.DEGRADED
                
        except requests.exceptions.Timeout:
            error_msg = f"LM Studio connection timeout after {timeout}s"
            logger.warning(f"⚠️ {error_msg}")
            self.service_health.lm_studio = ServiceStatus.DEGRADED
            self.service_health.error_messages["lm_studio"] = error_msg
            
            logger.warning("💡 Suggestion: Check if LM Studio is running on localhost:1234")
            return ServiceStatus.DEGRADED
            
        except requests.exceptions.ConnectionError:
            error_msg = f"Cannot connect to LM Studio at {base_url}"
            logger.error(f"❌ {error_msg}")
            self.service_health.lm_studio = ServiceStatus.UNHEALTHY
            self.service_health.error_messages["lm_studio"] = error_msg
            
            logger.error("💡 Suggestion: Start LM Studio and ensure it's listening on localhost:1234")
            return ServiceStatus.UNHEALTHY
            
        except Exception as e:
            error_msg = f"LM Studio health check failed: {str(e)}"
            logger.error(f"❌ {error_msg}")
            self.service_health.lm_studio = ServiceStatus.UNHEALTHY
            self.service_health.error_messages["lm_studio"] = error_msg
            
            if self.metrics:
                self.metrics.lm_studio_failures += 1
            
            return ServiceStatus.UNHEALTHY
    
    @contextmanager
    def timeout_handler(self, timeout_seconds: float, operation_name: str = "operation"):
        """
        Context manager for handling operation timeouts.
        
        Args:
            timeout_seconds: Timeout in seconds
            operation_name: Name of the operation for logging
        """
        import signal
        
        def timeout_handler_func(signum, frame):
            raise TimeoutError(f"{operation_name} timed out after {timeout_seconds}s")
        
        # Set up timeout (Unix only)
        if hasattr(signal, 'SIGALRM'):
            old_handler = signal.signal(signal.SIGALRM, timeout_handler_func)
            signal.alarm(int(timeout_seconds))
        
        try:
            start_time = time.time()
            yield
            elapsed = time.time() - start_time
            logger.debug(f"⚡ {operation_name} completed in {elapsed:.3f}s")
            
        except TimeoutError as e:
            logger.error(f"⏰ Timeout: {e}")
            if self.metrics:
                self.metrics.timeout_errors += 1
            raise
            
        finally:
            # Clean up timeout (Unix only)
            if hasattr(signal, 'SIGALRM'):
                signal.alarm(0)
                signal.signal(signal.SIGALRM, old_handler)
    
    def with_error_handling(
        self,
        operation_name: str,
        severity: ErrorSeverity = ErrorSeverity.MEDIUM,
        fallback_value: Any = None,
        raise_on_error: bool = True
    ):
        """
        Decorator for comprehensive error handling with logging and metrics.
        
        Args:
            operation_name: Name of the operation for logging
            severity: Error severity level
            fallback_value: Value to return on error (if raise_on_error=False)
            raise_on_error: Whether to raise exceptions or return fallback
        """
        def decorator(func: Callable) -> Callable:
            @functools.wraps(func)
            def wrapper(*args, **kwargs):
                start_time = time.time()
                
                try:
                    logger.debug(f"🔄 Starting {operation_name}")
                    result = func(*args, **kwargs)
                    
                    elapsed = time.time() - start_time
                    logger.debug(f"✅ {operation_name} completed in {elapsed:.3f}s")
                    
                    # Track performance metrics
                    if self.metrics:
                        self.metrics.query_count += 1
                        self.metrics.total_response_time += elapsed
                        self.metrics.successful_queries += 1
                    
                    return result
                    
                except Exception as e:
                    elapsed = time.time() - start_time
                    error_msg = f"{operation_name} failed after {elapsed:.3f}s: {str(e)}"
                    
                    # Log based on severity
                    if severity == ErrorSeverity.CRITICAL:
                        logger.critical(f"🚨 CRITICAL: {error_msg}")
                    elif severity == ErrorSeverity.HIGH:
                        logger.error(f"❌ ERROR: {error_msg}")
                    elif severity == ErrorSeverity.MEDIUM:
                        logger.warning(f"⚠️ WARNING: {error_msg}")
                    else:
                        logger.info(f"ℹ️ INFO: {error_msg}")
                    
                    # Track failure metrics
                    if self.metrics:
                        self.metrics.query_count += 1
                        self.metrics.total_response_time += elapsed
                        self.metrics.failed_queries += 1
                    
                    # Log full traceback for debugging
                    if severity in [ErrorSeverity.HIGH, ErrorSeverity.CRITICAL]:
                        logger.opt(exception=True).debug(f"Full traceback for {operation_name}")
                    
                    if raise_on_error:
                        raise
                    else:
                        logger.info(f"🔄 Returning fallback value for {operation_name}")
                        return fallback_value
            
            return wrapper
        return decorator
    
    def get_performance_metrics(self) -> Dict[str, Any]:
        """
        Get current performance metrics.
        
        Returns:
            Dict: Performance metrics and statistics
        """
        if not self.metrics:
            return {"performance_tracking": "disabled"}
        
        return {
            "performance_tracking": "enabled",
            "query_count": self.metrics.query_count,
            "successful_queries": self.metrics.successful_queries,
            "failed_queries": self.metrics.failed_queries,
            "success_rate_percent": round(self.metrics.success_rate, 2),
            "average_response_time_ms": round(self.metrics.average_response_time * 1000, 2),
            "total_response_time_seconds": round(self.metrics.total_response_time, 2),
            "uptime_hours": round(self.metrics.uptime_hours, 2),
            "error_breakdown": {
                "lm_studio_failures": self.metrics.lm_studio_failures,
                "vector_store_failures": self.metrics.vector_store_failures,
                "timeout_errors": self.metrics.timeout_errors,
                "validation_errors": self.metrics.validation_errors
            }
        }
    
    def get_service_health(self) -> Dict[str, Any]:
        """
        Get current service health status.
        
        Returns:
            Dict: Service health information
        """
        return {
            "vector_store": self.service_health.vector_store.value,
            "lm_studio": self.service_health.lm_studio.value,
            "embedding_model": self.service_health.embedding_model.value,
            "reranker_model": self.service_health.reranker_model.value,
            "last_check": self.service_health.last_check,
            "error_messages": self.service_health.error_messages,
            "overall_status": self._calculate_overall_health().value
        }
    
    def _calculate_overall_health(self) -> ServiceStatus:
        """Calculate overall system health based on individual services."""
        statuses = [
            self.service_health.vector_store,
            self.service_health.lm_studio,
            self.service_health.embedding_model,
            self.service_health.reranker_model
        ]
        
        # If any critical service is unhealthy, system is unhealthy
        if ServiceStatus.UNHEALTHY in statuses:
            return ServiceStatus.UNHEALTHY
        
        # If any service is degraded, system is degraded
        if ServiceStatus.DEGRADED in statuses:
            return ServiceStatus.DEGRADED
        
        # If all services are healthy, system is healthy
        if all(status == ServiceStatus.HEALTHY for status in statuses):
            return ServiceStatus.HEALTHY
        
        # Default to unknown if we can't determine
        return ServiceStatus.UNKNOWN
    
    def run_health_check(
        self,
        vector_store_dir: Union[str, Path],
        lm_studio_url: str = "http://localhost:1234/v1",
        lm_studio_model: str = "qwen3-4b-instruct",
        include_offline_check: bool = False
    ) -> Dict[str, Any]:
        """
        Run comprehensive health check on all services.
        
        Args:
            vector_store_dir: Path to vector store directory
            lm_studio_url: LM Studio API URL
            lm_studio_model: LM Studio model name
            include_offline_check: Whether to include offline operation verification
            
        Returns:
            Dict: Complete health check results
        """
        logger.info("🔍 Running comprehensive health check...")
        
        # Check vector store
        self.check_vector_store_health(vector_store_dir)
        
        # Check LM Studio
        self.check_lm_studio_health(lm_studio_url, lm_studio_model)
        
        # Update last check time
        self.service_health.last_check = time.time()
        
        health_status = self.get_service_health()
        performance_metrics = self.get_performance_metrics()
        
        # Include offline verification if requested
        offline_status = None
        if include_offline_check:
            try:
                from offline_verification import run_offline_verification
                
                logger.info("🔒 Including offline operation verification...")
                offline_result = run_offline_verification(
                    vector_store_dir=vector_store_dir,
                    lm_studio_url=lm_studio_url,
                    lm_studio_model=lm_studio_model,
                    enforce_offline=False,
                    strict_mode=False
                )
                
                offline_status = {
                    "offline_mode": offline_result.offline_mode.value,
                    "network_status": offline_result.network_status.value,
                    "verification_time": offline_result.verification_time,
                    "local_services_healthy": sum(
                        1 for s in offline_result.local_services 
                        if s.status.value == "healthy"
                    ),
                    "network_dependencies": len(offline_result.network_dependencies),
                    "errors": offline_result.errors,
                    "warnings": offline_result.warnings,
                    "recommendations": offline_result.recommendations
                }
                
            except ImportError:
                logger.warning("⚠️ Offline verification module not available")
                offline_status = {"status": "module_not_available"}
            except Exception as e:
                logger.warning(f"⚠️ Offline verification failed: {e}")
                offline_status = {"status": "verification_failed", "error": str(e)}
        
        overall_status = health_status["overall_status"]
        
        if overall_status == "healthy":
            logger.info("✅ All services healthy")
        elif overall_status == "degraded":
            logger.warning("⚠️ Some services degraded")
        else:
            logger.error("❌ System unhealthy")
        
        result = {
            "timestamp": time.time(),
            "overall_status": overall_status,
            "services": health_status,
            "performance": performance_metrics,
            "recommendations": self._generate_recommendations()
        }
        
        if offline_status:
            result["offline_operation"] = offline_status
        
        return result
    
    def _generate_recommendations(self) -> List[str]:
        """Generate recommendations based on current system state."""
        recommendations = []
        
        if self.service_health.vector_store == ServiceStatus.UNHEALTHY:
            recommendations.append("Run 'python ingest.py' to create or rebuild the vector store")
        
        if self.service_health.lm_studio == ServiceStatus.UNHEALTHY:
            recommendations.append("Start LM Studio and ensure it's running on localhost:1234")
        
        if self.service_health.lm_studio == ServiceStatus.DEGRADED:
            recommendations.append("Check LM Studio model loading and performance")
        
        if self.metrics and self.metrics.success_rate < 90:
            recommendations.append("Investigate frequent query failures")
        
        if self.metrics and self.metrics.average_response_time > 0.1:
            recommendations.append("Consider enabling fast mode for better performance")
        
        return recommendations


# Global error handler instance
_global_error_handler: Optional[VintageStoryErrorHandler] = None


def get_error_handler() -> VintageStoryErrorHandler:
    """Get or create global error handler instance."""
    global _global_error_handler
    
    if _global_error_handler is None:
        # Create logs directory
        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)
        
        _global_error_handler = VintageStoryErrorHandler(
            log_level=os.getenv("LOG_LEVEL", "INFO"),
            log_file="logs/vintage_story_rag.log",
            enable_performance_tracking=True
        )
    
    return _global_error_handler


# Convenience decorators using global handler
def with_error_handling(
    operation_name: str,
    severity: ErrorSeverity = ErrorSeverity.MEDIUM,
    fallback_value: Any = None,
    raise_on_error: bool = True
):
    """Convenience decorator using global error handler."""
    return get_error_handler().with_error_handling(
        operation_name, severity, fallback_value, raise_on_error
    )


def validate_query_input(query: str, max_length: int = 500) -> str:
    """Convenience function using global error handler."""
    return get_error_handler().validate_query_input(query, max_length)


def run_health_check(
    vector_store_dir: Union[str, Path],
    lm_studio_url: str = "http://localhost:1234/v1",
    lm_studio_model: str = "qwen3-4b-instruct",
    include_offline_check: bool = False
) -> Dict[str, Any]:
    """Convenience function using global error handler."""
    return get_error_handler().run_health_check(
        vector_store_dir, lm_studio_url, lm_studio_model, include_offline_check
    )


if __name__ == "__main__":
    """Test the error handling system."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Test Vintage Story RAG Error Handling")
    parser.add_argument("--vector-store-dir", default="chroma_vs_wiki",
                       help="Vector store directory to check")
    parser.add_argument("--lm-studio-url", default="http://localhost:1234/v1",
                       help="LM Studio API URL")
    parser.add_argument("--model", default="qwen3-4b-instruct",
                       help="LM Studio model name")
    parser.add_argument("--test-query", default="How do I make steel?",
                       help="Test query for validation")
    
    args = parser.parse_args()
    
    # Initialize error handler
    error_handler = get_error_handler()
    
    print("🧪 Testing Vintage Story RAG Error Handling System")
    print("=" * 60)
    
    # Test input validation
    print("\n1. Testing input validation...")
    try:
        validated_query = error_handler.validate_query_input(args.test_query)
        print(f"✅ Query validation passed: '{validated_query}'")
    except ValueError as e:
        print(f"❌ Query validation failed: {e}")
    
    # Test invalid inputs
    test_cases = ["", "   ", "x" * 1000, None]
    for test_case in test_cases:
        try:
            if test_case is None:
                continue  # Skip None test as it would cause TypeError
            error_handler.validate_query_input(test_case)
            print(f"⚠️ Unexpected success for: {repr(test_case)}")
        except ValueError:
            print(f"✅ Correctly rejected invalid input: {repr(test_case)}")
    
    # Test health checks
    print("\n2. Running health checks...")
    health_results = error_handler.run_health_check(
        args.vector_store_dir,
        args.lm_studio_url,
        args.model
    )
    
    print(f"Overall Status: {health_results['overall_status']}")
    print(f"Vector Store: {health_results['services']['vector_store']}")
    print(f"LM Studio: {health_results['services']['lm_studio']}")
    
    if health_results['recommendations']:
        print("\nRecommendations:")
        for rec in health_results['recommendations']:
            print(f"  💡 {rec}")
    
    # Test performance metrics
    print("\n3. Performance metrics...")
    metrics = error_handler.get_performance_metrics()
    if metrics.get("performance_tracking") == "enabled":
        print(f"Query Count: {metrics['query_count']}")
        print(f"Success Rate: {metrics['success_rate_percent']}%")
        print(f"Average Response Time: {metrics['average_response_time_ms']}ms")
        print(f"Uptime: {metrics['uptime_hours']:.2f} hours")
    else:
        print("Performance tracking disabled")
    
    print("\n✅ Error handling system test completed")