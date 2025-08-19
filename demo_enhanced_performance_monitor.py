#!/usr/bin/env python3
"""
Demo: Enhanced Performance Monitor Integration

This demo shows how to integrate the enhanced performance monitor with
model configuration to track performance, generate warnings, and provide
optimization recommendations.
"""

import time
from unittest.mock import Mock

from enhanced_performance_monitor import EnhancedPerformanceMonitor
from model_config import ModelConfiguration, ModelRegistry
from query_engine import QueryResponse, LLMResponse


def demo_enhanced_performance_monitoring():
    """Demonstrate enhanced performance monitoring capabilities."""
    print("Enhanced Performance Monitor Integration Demo")
    print("=" * 50)
    
    # Initialize enhanced performance monitor
    monitor = EnhancedPerformanceMonitor(
        target_latency_ms=100.0,
        enable_real_time_monitoring=False  # Disable for demo
    )
    
    print("\n1. Model Configuration Setup")
    print("-" * 30)
    
    # Create different model configurations to compare
    fast_config = ModelConfiguration(
        embedding_model="all-MiniLM-L6-v2",
        reranker_model="cross-encoder/ms-marco-MiniLM-L6-v2",
        lm_studio_model="qwen3-4b-instruct",
        performance_target_ms=100.0,
        enable_performance_warnings=True
    )
    
    quality_config = ModelConfiguration(
        embedding_model="all-mpnet-base-v2",
        reranker_model="cross-encoder/ms-marco-MiniLM-L12-v2",
        lm_studio_model="qwen3-4b-instruct",
        performance_target_ms=100.0,
        enable_performance_warnings=True
    )
    
    print(f"Fast Config: {fast_config.embedding_model} + {fast_config.reranker_model}")
    print(f"Quality Config: {quality_config.embedding_model} + {quality_config.reranker_model}")
    
    print("\n2. Tracking Model Operations")
    print("-" * 30)
    
    # Simulate model loading operations
    print("Loading embedding models...")
    
    # Fast model loading
    monitor.track_model_operation(
        model_name="all-MiniLM-L6-v2",
        model_type="embedding",
        operation="load",
        operation_time_ms=800.0,  # Fast loading
        memory_usage_mb=150.0,
        memory_delta_mb=90.0
    )
    
    # Quality model loading (slower)
    monitor.track_model_operation(
        model_name="all-mpnet-base-v2",
        model_type="embedding",
        operation="load",
        operation_time_ms=2200.0,  # Slower loading
        memory_usage_mb=420.0,
        memory_delta_mb=420.0
    )
    
    print("Model loading operations tracked")
    
    print("\n3. Simulating Query Performance")
    print("-" * 30)
    
    # Create mock query responses
    def create_mock_query_response(latency_ms: float):
        mock_response = Mock(spec=QueryResponse)
        mock_response.query = "How do I make steel in Vintage Story?"
        mock_response.expanded_query = "How do I make steel in Vintage Story crafting"
        mock_response.results = []
        mock_response.total_time = latency_ms / 1000.0
        mock_response.retrieval_time = (latency_ms * 0.4) / 1000.0
        mock_response.rerank_time = (latency_ms * 0.2) / 1000.0
        return mock_response
    
    def create_mock_llm_response(generation_ms: float):
        mock_response = Mock(spec=LLMResponse)
        mock_response.answer = "To make steel in Vintage Story, you need..."
        mock_response.sources = []
        mock_response.generation_time = generation_ms / 1000.0
        mock_response.error = None
        return mock_response
    
    # Simulate queries with different configurations
    queries = [
        "How do I make steel?",
        "What animals can I domesticate?",
        "How do I build a windmill?",
        "What crops can I grow?",
        "How do I make bronze tools?"
    ]
    
    print("Running queries with fast configuration...")
    for i, query in enumerate(queries):
        # Fast config: good performance
        query_response = create_mock_query_response(75.0 + i * 5)  # 75-95ms
        llm_response = create_mock_llm_response(40.0 + i * 2)  # 40-48ms
        
        # Track model inference operations
        monitor.track_model_operation(
            model_name="all-MiniLM-L6-v2",
            model_type="embedding",
            operation="inference",
            operation_time_ms=15.0 + i,
            memory_usage_mb=150.0,
            confidence_score=0.75 + i * 0.02
        )
        
        monitor.track_model_operation(
            model_name="cross-encoder/ms-marco-MiniLM-L6-v2",
            model_type="reranker",
            operation="inference",
            operation_time_ms=8.0 + i,
            memory_usage_mb=90.0,
            confidence_score=0.78 + i * 0.02
        )
        
        # Track configuration performance
        monitor.track_configuration_performance(
            config=fast_config,
            query=query,
            query_response=query_response,
            llm_response=llm_response
        )
    
    print("Running queries with quality configuration...")
    for i, query in enumerate(queries):
        # Quality config: slower but better quality
        query_response = create_mock_query_response(120.0 + i * 8)  # 120-152ms
        llm_response = create_mock_llm_response(45.0 + i * 3)  # 45-57ms
        
        # Track model inference operations
        monitor.track_model_operation(
            model_name="all-mpnet-base-v2",
            model_type="embedding",
            operation="inference",
            operation_time_ms=35.0 + i * 2,
            memory_usage_mb=420.0,
            confidence_score=0.85 + i * 0.02
        )
        
        monitor.track_model_operation(
            model_name="cross-encoder/ms-marco-MiniLM-L12-v2",
            model_type="reranker",
            operation="inference",
            operation_time_ms=15.0 + i * 2,
            memory_usage_mb=130.0,
            confidence_score=0.88 + i * 0.02
        )
        
        # Track configuration performance
        monitor.track_configuration_performance(
            config=quality_config,
            query=query,
            query_response=query_response,
            llm_response=llm_response
        )
    
    print("\n4. Performance Analysis")
    print("-" * 30)
    
    # Get model performance summary
    model_summary = monitor.get_model_performance_summary(hours=1)
    print(f"Total model operations: {model_summary['total_operations']}")
    print(f"Unique models tracked: {model_summary['unique_models']}")
    
    print("\nModel performance breakdown:")
    for model_name, summary in model_summary['model_summaries'].items():
        print(f"\n{model_name}:")
        for operation, stats in summary['operations'].items():
            print(f"  {operation}: {stats['average_time_ms']:.1f}ms avg, {stats['success_rate']:.1%} success")
    
    print("\n5. Configuration Comparison")
    print("-" * 30)
    
    comparison = monitor.get_configuration_comparison()
    print(f"Configurations compared: {comparison['total_configurations']}")
    
    print("\nBest performers by metric:")
    for metric, best in comparison['best_performers'].items():
        print(f"  {metric.capitalize()}: {best['models']}")
        if metric == 'latency':
            print(f"    Average latency: {best['average_latency_ms']:.1f}ms")
        elif metric == 'memory':
            print(f"    Peak memory: {best['peak_memory_mb']:.1f}MB")
        elif metric == 'quality':
            print(f"    Average confidence: {best['average_confidence']:.2f}")
        elif metric == 'overall':
            print(f"    Overall score: {best['overall_score']:.2f}")
    
    print("\nDetailed comparison:")
    for config in comparison['comparisons']:
        print(f"\nConfiguration: {config['embedding_model']} + {config['reranker_model']}")
        print(f"  Queries: {config['total_queries']} (success rate: {config['success_rate']:.1%})")
        print(f"  Latency: {config['average_latency_ms']:.1f}ms (rank #{config['rank_latency']})")
        print(f"  Memory: {config['peak_memory_mb']:.1f}MB (rank #{config['rank_memory']})")
        print(f"  Quality: {config['average_confidence']:.2f} (rank #{config['rank_quality']})")
        print(f"  Overall score: {config['overall_score']:.2f}")
        
        if config['performance_warnings'] > 0:
            print(f"  Performance warnings: {config['performance_warnings']}")
        if config['optimization_recommendations'] > 0:
            print(f"  Optimization recommendations: {config['optimization_recommendations']}")
    
    print("\n6. Performance Recommendations")
    print("-" * 30)
    
    print("Recommendations for fast configuration:")
    fast_recommendations = monitor.get_performance_recommendations(fast_config)
    for rec in fast_recommendations:
        print(f"  • {rec}")
    
    print("\nRecommendations for quality configuration:")
    quality_recommendations = monitor.get_performance_recommendations(quality_config)
    for rec in quality_recommendations:
        print(f"  • {rec}")
    
    print("\n7. Performance Warnings")
    print("-" * 30)
    
    print("Checking performance warnings for each configuration...")
    
    print("\nFast configuration warnings:")
    monitor.display_performance_warnings(fast_config)
    
    print("\nQuality configuration warnings:")
    monitor.display_performance_warnings(quality_config)
    
    print("\n8. Usage Summary")
    print("-" * 30)
    
    # Get overall performance summary
    overall_summary = monitor.get_performance_summary(hours=1)
    print(f"Total queries processed: {overall_summary['query_performance']['total_queries']}")
    print(f"Success rate: {overall_summary['query_performance']['success_rate']:.1%}")
    print(f"Average response time: {overall_summary['query_performance']['average_response_time_ms']:.1f}ms")
    print(f"Target achievement rate: {overall_summary['query_performance']['target_achievement_rate']:.1%}")
    print(f"Average confidence: {overall_summary['confidence_metrics']['average_confidence']:.2f}")
    print(f"Current memory usage: {overall_summary['memory_metrics']['current_usage_mb']:.1f}MB")
    print(f"Performance score: {overall_summary['performance_score']:.2f}")
    
    if overall_summary['alerts']:
        print(f"\nRecent alerts: {len(overall_summary['alerts'])}")
        for alert in overall_summary['alerts'][-3:]:  # Show last 3 alerts
            print(f"  • {alert['type']}: {alert['message']}")
    
    print("\nDemo Complete!")
    print("\nKey Benefits of Enhanced Performance Monitoring:")
    print("• Model-specific performance tracking")
    print("• Configuration comparison and ranking")
    print("• Automatic performance warnings")
    print("• Optimization recommendations")
    print("• Real-time performance alerts")
    print("• Historical performance analysis")


if __name__ == "__main__":
    demo_enhanced_performance_monitoring()