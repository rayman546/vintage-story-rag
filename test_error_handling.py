#!/usr/bin/env python3
"""
Test script for Vintage Story RAG Error Handling System

This script tests various error conditions and validates that the error handling
system responds appropriately with graceful degradation.
"""

import sys
import time
from pathlib import Path

from error_handling import get_error_handler, validate_query_input, run_health_check
from loguru import logger


def test_input_validation():
    """Test input validation with various edge cases."""
    print("🧪 Testing Input Validation")
    print("-" * 40)
    
    error_handler = get_error_handler()
    
    # Valid inputs
    valid_queries = [
        "How do I make steel?",
        "What animals can I domesticate?",
        "Where do I find copper ore?",
        "a" * 400,  # Max length
    ]
    
    for query in valid_queries:
        try:
            validated = error_handler.validate_query_input(query)
            print(f"✅ Valid: '{query[:50]}{'...' if len(query) > 50 else ''}' -> '{validated[:50]}{'...' if len(validated) > 50 else ''}'")
        except Exception as e:
            print(f"❌ Unexpected failure: '{query[:50]}...' -> {e}")
    
    # Invalid inputs
    invalid_queries = [
        "",  # Empty
        "   ",  # Whitespace only
        "a" * 1000,  # Too long
        "\x00test",  # Null character
        "test\n\n\ntest",  # Multiple newlines
    ]
    
    for query in invalid_queries:
        try:
            validated = error_handler.validate_query_input(query)
            print(f"⚠️ Unexpected success: '{repr(query)[:50]}...' -> '{validated}'")
        except ValueError as e:
            print(f"✅ Correctly rejected: '{repr(query)[:50]}...' -> {e}")
        except Exception as e:
            print(f"❌ Unexpected error type: '{repr(query)[:50]}...' -> {type(e).__name__}: {e}")
    
    print()


def test_health_checks():
    """Test health check functionality."""
    print("🔍 Testing Health Checks")
    print("-" * 40)
    
    # Test with default paths
    try:
        health_results = run_health_check(
            "chroma_vs_wiki",
            "http://localhost:1234/v1",
            "qwen3-4b-instruct"
        )
        
        print(f"Overall Status: {health_results['overall_status']}")
        print("Service Status:")
        for service, status in health_results['services'].items():
            emoji = "✅" if status == "healthy" else "⚠️" if status == "degraded" else "❌"
            print(f"  {emoji} {service}: {status}")
        
        if health_results.get('recommendations'):
            print("\nRecommendations:")
            for rec in health_results['recommendations']:
                print(f"  💡 {rec}")
        
        print(f"\nPerformance Metrics:")
        perf = health_results.get('performance', {})
        if perf.get('performance_tracking') == 'enabled':
            print(f"  Query Count: {perf.get('query_count', 0)}")
            print(f"  Success Rate: {perf.get('success_rate_percent', 0)}%")
            print(f"  Avg Response Time: {perf.get('average_response_time_ms', 0)}ms")
        else:
            print("  Performance tracking disabled")
        
    except Exception as e:
        print(f"❌ Health check failed: {e}")
    
    print()


def test_performance_tracking():
    """Test performance metrics tracking."""
    print("📊 Testing Performance Tracking")
    print("-" * 40)
    
    error_handler = get_error_handler()
    
    # Simulate some operations
    @error_handler.with_error_handling("test_operation", raise_on_error=False)
    def test_operation(should_fail=False):
        time.sleep(0.1)  # Simulate work
        if should_fail:
            raise ValueError("Simulated failure")
        return "success"
    
    # Run successful operations
    for i in range(5):
        result = test_operation(should_fail=False)
        print(f"✅ Operation {i+1}: {result}")
    
    # Run failing operations
    for i in range(2):
        result = test_operation(should_fail=True)
        print(f"❌ Operation {i+6}: {result}")
    
    # Check metrics
    metrics = error_handler.get_performance_metrics()
    if metrics.get('performance_tracking') == 'enabled':
        print(f"\nMetrics after {metrics['query_count']} operations:")
        print(f"  Success Rate: {metrics['success_rate_percent']}%")
        print(f"  Average Response Time: {metrics['average_response_time_ms']}ms")
        print(f"  Failed Queries: {metrics['failed_queries']}")
    
    print()


def test_timeout_handling():
    """Test timeout handling."""
    print("⏰ Testing Timeout Handling")
    print("-" * 40)
    
    error_handler = get_error_handler()
    
    # Test successful operation within timeout
    try:
        with error_handler.timeout_handler(2.0, "fast_operation"):
            time.sleep(0.5)
            print("✅ Fast operation completed within timeout")
    except Exception as e:
        print(f"❌ Unexpected timeout: {e}")
    
    # Test operation that should timeout (only on Unix systems)
    import signal
    if hasattr(signal, 'SIGALRM'):
        try:
            with error_handler.timeout_handler(1.0, "slow_operation"):
                time.sleep(2.0)
                print("❌ Slow operation should have timed out")
        except TimeoutError as e:
            print(f"✅ Correctly timed out: {e}")
        except Exception as e:
            print(f"⚠️ Different error type: {type(e).__name__}: {e}")
    else:
        print("⚠️ Timeout testing skipped (not supported on Windows)")
    
    print()


def test_service_status_tracking():
    """Test service status tracking."""
    print("🔧 Testing Service Status Tracking")
    print("-" * 40)
    
    error_handler = get_error_handler()
    
    # Test vector store health check
    vector_status = error_handler.check_vector_store_health("chroma_vs_wiki")
    print(f"Vector Store Status: {vector_status.value}")
    
    # Test LM Studio health check
    lm_status = error_handler.check_lm_studio_health()
    print(f"LM Studio Status: {lm_status.value}")
    
    # Get overall service health
    health = error_handler.get_service_health()
    print(f"Overall Health: {health['overall_status']}")
    
    if health['error_messages']:
        print("Error Messages:")
        for service, msg in health['error_messages'].items():
            print(f"  {service}: {msg}")
    
    print()


def main():
    """Run all error handling tests."""
    print("🧪 Vintage Story RAG Error Handling Test Suite")
    print("=" * 60)
    print()
    
    # Initialize error handler
    error_handler = get_error_handler()
    
    # Run tests
    test_input_validation()
    test_health_checks()
    test_performance_tracking()
    test_timeout_handling()
    test_service_status_tracking()
    
    print("✅ Error handling test suite completed")
    print()
    
    # Final system status
    print("📋 Final System Status")
    print("-" * 40)
    
    try:
        health_results = run_health_check(
            "chroma_vs_wiki",
            "http://localhost:1234/v1",
            "qwen3-4b-instruct"
        )
        
        status = health_results['overall_status']
        if status == 'healthy':
            print("🟢 System is healthy and ready for queries")
        elif status == 'degraded':
            print("🟡 System is degraded but functional")
        else:
            print("🔴 System has health issues")
        
        if health_results.get('recommendations'):
            print("\n💡 Recommendations to improve system health:")
            for rec in health_results['recommendations']:
                print(f"  • {rec}")
    
    except Exception as e:
        print(f"🔴 System health check failed: {e}")


if __name__ == "__main__":
    main()