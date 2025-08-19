#!/usr/bin/env python3
"""
Test Enhanced Performance Monitor with Model Configuration Integration

This module tests the enhanced performance monitoring system that integrates
with model configuration to provide model-specific tracking and recommendations.
"""

import unittest
import time
from unittest.mock import Mock, patch, MagicMock
from dataclasses import dataclass
from typing import List, Optional

# Import the modules we're testing
from enhanced_performance_monitor import (
    EnhancedPerformanceMonitor,
    ModelPerformanceMetrics,
    ModelConfigurationProfile
)
from model_config import ModelConfiguration, ModelRegistry, ModelInfo, ModelSize, ModelSpeed
from query_engine import QueryResponse, LLMResponse


class TestEnhancedPerformanceMonitor(unittest.TestCase):
    """Test cases for EnhancedPerformanceMonitor."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Create a mock model registry
        self.mock_registry = ModelRegistry()
        
        # Create enhanced performance monitor
        self.monitor = EnhancedPerformanceMonitor(
            model_registry=self.mock_registry,
            target_latency_ms=100.0,
            enable_real_time_monitoring=False  # Disable for testing
        )
        
        # Create test model configuration
        self.test_config = ModelConfiguration(
            embedding_model="all-MiniLM-L6-v2",
            reranker_model="cross-encoder/ms-marco-MiniLM-L6-v2",
            lm_studio_model="qwen3-4b-instruct",
            performance_target_ms=100.0,
            enable_performance_warnings=True
        )
        
        # Create mock query response
        self.mock_query_response = Mock(spec=QueryResponse)
        self.mock_query_response.query = "test query"
        self.mock_query_response.expanded_query = "test query expanded"
        self.mock_query_response.results = []
        self.mock_query_response.total_time = 0.08  # 80ms
        self.mock_query_response.retrieval_time = 0.03  # 30ms
        self.mock_query_response.rerank_time = 0.02  # 20ms
        
        # Create mock LLM response
        self.mock_llm_response = Mock(spec=LLMResponse)
        self.mock_llm_response.answer = "test answer"
        self.mock_llm_response.sources = []
        self.mock_llm_response.generation_time = 0.05  # 50ms
        self.mock_llm_response.error = None
    
    def test_track_model_operation(self):
        """Test tracking individual model operations."""
        # Track a model loading operation
        metrics = self.monitor.track_model_operation(
            model_name="all-MiniLM-L6-v2",
            model_type="embedding",
            operation="load",
            operation_time_ms=1500.0,
            memory_usage_mb=150.0,
            memory_delta_mb=90.0
        )
        
        # Verify metrics were recorded
        self.assertEqual(metrics.model_name, "all-MiniLM-L6-v2")
        self.assertEqual(metrics.model_type, "embedding")
        self.assertEqual(metrics.operation, "load")
        self.assertEqual(metrics.operation_time_ms, 1500.0)
        self.assertEqual(metrics.memory_usage_mb, 150.0)
        self.assertEqual(metrics.memory_delta_mb, 90.0)
        
        # Verify metrics were stored
        self.assertEqual(len(self.monitor.model_metrics), 1)
        self.assertEqual(self.monitor.model_loading_times["all-MiniLM-L6-v2"], 1500.0)
    
    def test_track_configuration_performance(self):
        """Test tracking performance for a specific configuration."""
        # Mock the base track_query_performance method
        with patch.object(self.monitor, 'track_query_performance') as mock_track:
            mock_metrics = Mock()
            mock_metrics.total_time_ms = 120.0
            mock_metrics.memory_usage_mb = 500.0
            mock_metrics.confidence_score = 0.8
            mock_metrics.timestamp = time.time()
            mock_metrics.error = None
            mock_track.return_value = mock_metrics
            
            # Track configuration performance
            result = self.monitor.track_configuration_performance(
                config=self.test_config,
                query="test query",
                query_response=self.mock_query_response,
                llm_response=self.mock_llm_response
            )
            
            # Verify configuration profile was created
            config_hash = self.monitor._generate_config_hash(self.test_config)
            self.assertIn(config_hash, self.monitor.configuration_profiles)
            
            profile = self.monitor.configuration_profiles[config_hash]
            self.assertEqual(profile.embedding_model, "all-MiniLM-L6-v2")
            self.assertEqual(profile.reranker_model, "cross-encoder/ms-marco-MiniLM-L6-v2")
            self.assertEqual(profile.generation_model, "qwen3-4b-instruct")
            self.assertEqual(profile.total_queries, 1)
    
    def test_performance_warnings_for_slow_configuration(self):
        """Test that performance warnings are generated for slow configurations."""
        # Create a configuration that will exceed target latency
        slow_config = ModelConfiguration(
            embedding_model="all-mpnet-base-v2",  # Slower model
            reranker_model="cross-encoder/ms-marco-MiniLM-L12-v2",  # Slower model
            lm_studio_model="qwen3-4b-instruct",
            performance_target_ms=50.0,  # Low target
            enable_performance_warnings=True
        )
        
        # Mock slow performance metrics
        with patch.object(self.monitor, 'track_query_performance') as mock_track:
            mock_metrics = Mock()
            mock_metrics.total_time_ms = 150.0  # Exceeds 50ms target
            mock_metrics.memory_usage_mb = 800.0
            mock_metrics.confidence_score = 0.7
            mock_metrics.timestamp = time.time()
            mock_metrics.error = None
            mock_track.return_value = mock_metrics
            
            # Track performance multiple times to build up profile
            for _ in range(5):
                self.monitor.track_configuration_performance(
                    config=slow_config,
                    query="test query",
                    query_response=self.mock_query_response,
                    llm_response=self.mock_llm_response
                )
            
            # Check that warnings were generated
            config_hash = self.monitor._generate_config_hash(slow_config)
            profile = self.monitor.configuration_profiles[config_hash]
            
            # Should have performance warnings
            self.assertGreater(len(profile.performance_warnings), 0)
            
            # Should have optimization recommendations
            self.assertGreater(len(profile.optimization_recommendations), 0)
    
    def test_model_loading_alerts(self):
        """Test that alerts are generated for slow model loading."""
        # Track a very slow model loading operation
        with patch.object(self.monitor, '_create_alert') as mock_alert:
            self.monitor.track_model_operation(
                model_name="large-model",
                model_type="embedding",
                operation="load",
                operation_time_ms=12000.0,  # 12 seconds - very slow
                memory_usage_mb=1000.0,
                memory_delta_mb=500.0
            )
            
            # Verify alerts were created (should be 2: loading slow + memory spike)
            self.assertEqual(mock_alert.call_count, 2)
            
            # Check that one of the alerts is for slow loading
            call_args_list = [call[1] for call in mock_alert.call_args_list]
            loading_alerts = [args for args in call_args_list if args['alert_type'] == 'model_loading_slow']
            self.assertEqual(len(loading_alerts), 1)
            
            loading_alert = loading_alerts[0]
            self.assertEqual(loading_alert['severity'], 'high')
            self.assertIn('large-model', loading_alert['message'])
    
    def test_configuration_comparison(self):
        """Test comparison between different model configurations."""
        # Create two different configurations
        config1 = ModelConfiguration(
            embedding_model="all-MiniLM-L6-v2",
            reranker_model="cross-encoder/ms-marco-MiniLM-L6-v2",
            lm_studio_model="qwen3-4b-instruct"
        )
        
        config2 = ModelConfiguration(
            embedding_model="all-mpnet-base-v2",
            reranker_model="cross-encoder/ms-marco-MiniLM-L12-v2",
            lm_studio_model="qwen3-4b-instruct"
        )
        
        # Mock performance tracking for both configurations
        with patch.object(self.monitor, 'track_query_performance') as mock_track:
            # Config 1: Fast but lower quality
            mock_metrics1 = Mock()
            mock_metrics1.total_time_ms = 80.0
            mock_metrics1.memory_usage_mb = 300.0
            mock_metrics1.confidence_score = 0.7
            mock_metrics1.timestamp = time.time()
            mock_metrics1.error = None
            
            # Config 2: Slower but higher quality
            mock_metrics2 = Mock()
            mock_metrics2.total_time_ms = 150.0
            mock_metrics2.memory_usage_mb = 600.0
            mock_metrics2.confidence_score = 0.9
            mock_metrics2.timestamp = time.time()
            mock_metrics2.error = None
            
            # Track performance for config 1
            mock_track.return_value = mock_metrics1
            for _ in range(3):
                self.monitor.track_configuration_performance(
                    config=config1,
                    query="test query",
                    query_response=self.mock_query_response,
                    llm_response=self.mock_llm_response
                )
            
            # Track performance for config 2
            mock_track.return_value = mock_metrics2
            for _ in range(3):
                self.monitor.track_configuration_performance(
                    config=config2,
                    query="test query",
                    query_response=self.mock_query_response,
                    llm_response=self.mock_llm_response
                )
        
        # Get comparison
        comparison = self.monitor.get_configuration_comparison()
        
        # Verify comparison data
        self.assertEqual(comparison['total_configurations'], 2)
        self.assertIn('comparisons', comparison)
        self.assertIn('best_performers', comparison)
        
        # Verify best performers are identified
        best_performers = comparison['best_performers']
        self.assertIn('latency', best_performers)
        self.assertIn('memory', best_performers)
        self.assertIn('quality', best_performers)
        self.assertIn('overall', best_performers)
    
    def test_performance_recommendations(self):
        """Test generation of performance recommendations."""
        # Create a configuration profile with some performance data
        config_hash = self.monitor._generate_config_hash(self.test_config)
        profile = ModelConfigurationProfile(
            config_hash=config_hash,
            embedding_model=self.test_config.embedding_model,
            reranker_model=self.test_config.reranker_model,
            generation_model=self.test_config.lm_studio_model,
            total_queries=10,
            successful_queries=9,
            average_latency_ms=120.0,  # Exceeds 100ms target
            average_confidence=0.6,  # Low confidence
            first_used=time.time() - 3600,
            last_used=time.time()
        )
        
        self.monitor.configuration_profiles[config_hash] = profile
        
        # Get recommendations
        recommendations = self.monitor.get_performance_recommendations(self.test_config)
        
        # Verify recommendations were generated
        self.assertIsInstance(recommendations, list)
        self.assertGreater(len(recommendations), 0)
        
        # Check for specific recommendation types
        rec_text = ' '.join(recommendations)
        self.assertTrue(
            any(keyword in rec_text.lower() for keyword in ['faster', 'performance', 'consider', 'switch'])
        )
    
    def test_model_performance_summary(self):
        """Test generation of model performance summary."""
        # Add some model metrics
        self.monitor.track_model_operation(
            model_name="all-MiniLM-L6-v2",
            model_type="embedding",
            operation="load",
            operation_time_ms=1000.0,
            memory_usage_mb=150.0
        )
        
        self.monitor.track_model_operation(
            model_name="all-MiniLM-L6-v2",
            model_type="embedding",
            operation="inference",
            operation_time_ms=25.0,
            memory_usage_mb=150.0
        )
        
        # Get summary
        summary = self.monitor.get_model_performance_summary(hours=1)
        
        # Verify summary structure
        self.assertIn('total_operations', summary)
        self.assertIn('unique_models', summary)
        self.assertIn('model_summaries', summary)
        
        self.assertEqual(summary['total_operations'], 2)
        self.assertEqual(summary['unique_models'], 1)
        self.assertIn('all-MiniLM-L6-v2', summary['model_summaries'])
    
    def test_memory_spike_alert(self):
        """Test that memory spike alerts are generated."""
        with patch.object(self.monitor, '_create_alert') as mock_alert:
            # Track operation with large memory increase
            self.monitor.track_model_operation(
                model_name="memory-hungry-model",
                model_type="embedding",
                operation="load",
                operation_time_ms=2000.0,
                memory_usage_mb=1500.0,
                memory_delta_mb=150.0  # Large memory increase
            )
            
            # Verify memory spike alert was created
            mock_alert.assert_called_once()
            call_args = mock_alert.call_args[1]
            self.assertEqual(call_args['alert_type'], 'model_memory_spike')
    
    def test_configuration_hash_generation(self):
        """Test that configuration hashes are generated consistently."""
        config1 = ModelConfiguration(
            embedding_model="model1",
            reranker_model="model2",
            lm_studio_model="model3"
        )
        
        config2 = ModelConfiguration(
            embedding_model="model1",
            reranker_model="model2",
            lm_studio_model="model3"
        )
        
        config3 = ModelConfiguration(
            embedding_model="model1",
            reranker_model="model2",
            lm_studio_model="different_model"
        )
        
        hash1 = self.monitor._generate_config_hash(config1)
        hash2 = self.monitor._generate_config_hash(config2)
        hash3 = self.monitor._generate_config_hash(config3)
        
        # Same configurations should have same hash
        self.assertEqual(hash1, hash2)
        
        # Different configurations should have different hashes
        self.assertNotEqual(hash1, hash3)
    
    def test_cleanup_old_metrics(self):
        """Test cleanup of old metrics and profiles."""
        # Add some old metrics
        old_time = time.time() - (25 * 3600)  # 25 hours ago
        
        old_metric = ModelPerformanceMetrics(
            timestamp=old_time,
            model_name="old_model",
            model_type="embedding",
            operation="load",
            operation_time_ms=1000.0,
            memory_usage_mb=100.0,
            memory_delta_mb=50.0
        )
        
        self.monitor.model_metrics.append(old_metric)
        
        # Add old configuration profile
        old_config_hash = "old_config_hash"
        old_profile = ModelConfigurationProfile(
            config_hash=old_config_hash,
            embedding_model="old_embedding",
            reranker_model="old_reranker",
            generation_model="old_generation",
            last_used=old_time
        )
        
        self.monitor.configuration_profiles[old_config_hash] = old_profile
        
        # Add recent metric for comparison
        recent_metric = ModelPerformanceMetrics(
            timestamp=time.time(),
            model_name="recent_model",
            model_type="embedding",
            operation="load",
            operation_time_ms=1000.0,
            memory_usage_mb=100.0,
            memory_delta_mb=50.0
        )
        
        self.monitor.model_metrics.append(recent_metric)
        
        # Run cleanup
        self.monitor.cleanup_old_model_metrics()
        
        # Verify old data was cleaned up
        self.assertNotIn(old_config_hash, self.monitor.configuration_profiles)
        
        # Verify recent data was kept
        remaining_metrics = [m for m in self.monitor.model_metrics if m.model_name == "recent_model"]
        self.assertEqual(len(remaining_metrics), 1)


def run_enhanced_performance_monitor_demo():
    """Run a demonstration of the enhanced performance monitor."""
    print("Enhanced Performance Monitor Demo")
    print("=" * 50)
    
    # Create enhanced monitor
    monitor = EnhancedPerformanceMonitor(
        target_latency_ms=100.0,
        enable_real_time_monitoring=False
    )
    
    # Create test configurations
    fast_config = ModelConfiguration(
        embedding_model="all-MiniLM-L6-v2",
        reranker_model="cross-encoder/ms-marco-MiniLM-L6-v2",
        lm_studio_model="qwen3-4b-instruct",
        performance_target_ms=100.0
    )
    
    quality_config = ModelConfiguration(
        embedding_model="all-mpnet-base-v2",
        reranker_model="cross-encoder/ms-marco-MiniLM-L12-v2",
        lm_studio_model="qwen3-4b-instruct",
        performance_target_ms=100.0
    )
    
    print("\n1. Tracking Model Operations")
    print("-" * 30)
    
    # Simulate model loading
    monitor.track_model_operation(
        model_name="all-MiniLM-L6-v2",
        model_type="embedding",
        operation="load",
        operation_time_ms=1200.0,
        memory_usage_mb=150.0,
        memory_delta_mb=90.0
    )
    
    monitor.track_model_operation(
        model_name="all-mpnet-base-v2",
        model_type="embedding",
        operation="load",
        operation_time_ms=2500.0,
        memory_usage_mb=420.0,
        memory_delta_mb=420.0
    )
    
    print("Tracked model loading operations")
    
    print("\n2. Simulating Query Performance")
    print("-" * 30)
    
    # Create mock responses
    mock_query_response = Mock(spec=QueryResponse)
    mock_query_response.query = "How do I make steel?"
    mock_query_response.expanded_query = "How do I make steel in Vintage Story?"
    mock_query_response.results = []
    mock_query_response.total_time = 0.08
    mock_query_response.retrieval_time = 0.03
    mock_query_response.rerank_time = 0.02
    
    mock_llm_response = Mock(spec=LLMResponse)
    mock_llm_response.answer = "To make steel, you need..."
    mock_llm_response.sources = []
    mock_llm_response.generation_time = 0.05
    mock_llm_response.error = None
    
    # Mock the base performance tracking
    with patch.object(monitor, 'track_query_performance') as mock_track:
        # Fast config performance
        fast_metrics = Mock()
        fast_metrics.total_time_ms = 85.0
        fast_metrics.memory_usage_mb = 300.0
        fast_metrics.confidence_score = 0.75
        fast_metrics.timestamp = time.time()
        fast_metrics.error = None
        
        # Quality config performance
        quality_metrics = Mock()
        quality_metrics.total_time_ms = 140.0
        quality_metrics.memory_usage_mb = 650.0
        quality_metrics.confidence_score = 0.88
        quality_metrics.timestamp = time.time()
        quality_metrics.error = None
        
        # Simulate queries with fast config
        mock_track.return_value = fast_metrics
        for i in range(5):
            monitor.track_configuration_performance(
                config=fast_config,
                query=f"Query {i+1}",
                query_response=mock_query_response,
                llm_response=mock_llm_response
            )
        
        # Simulate queries with quality config
        mock_track.return_value = quality_metrics
        for i in range(5):
            monitor.track_configuration_performance(
                config=quality_config,
                query=f"Query {i+6}",
                query_response=mock_query_response,
                llm_response=mock_llm_response
            )
    
    print("Simulated query performance for two configurations")
    
    print("\n3. Model Performance Summary")
    print("-" * 30)
    
    model_summary = monitor.get_model_performance_summary(hours=1)
    print(f"Total operations: {model_summary['total_operations']}")
    print(f"Unique models: {model_summary['unique_models']}")
    
    for model_name, summary in model_summary['model_summaries'].items():
        print(f"\n{model_name}:")
        for operation, stats in summary['operations'].items():
            print(f"  {operation}: {stats['average_time_ms']:.1f}ms avg, {stats['success_rate']:.1%} success")
    
    print("\n4. Configuration Comparison")
    print("-" * 30)
    
    comparison = monitor.get_configuration_comparison()
    print(f"Configurations compared: {comparison['total_configurations']}")
    
    print("\nBest performers:")
    for metric, best in comparison['best_performers'].items():
        print(f"  {metric.capitalize()}: {best['models']}")
    
    print("\nDetailed comparison:")
    for config in comparison['comparisons']:
        print(f"  Config: {config['embedding_model']} + {config['reranker_model']}")
        print(f"    Latency: {config['average_latency_ms']:.1f}ms (rank #{config['rank_latency']})")
        print(f"    Memory: {config['peak_memory_mb']:.1f}MB (rank #{config['rank_memory']})")
        print(f"    Quality: {config['average_confidence']:.2f} (rank #{config['rank_quality']})")
        print(f"    Overall score: {config['overall_score']:.2f}")
    
    print("\n5. Performance Recommendations")
    print("-" * 30)
    
    recommendations = monitor.get_performance_recommendations(fast_config)
    print("Recommendations for fast config:")
    for rec in recommendations:
        print(f"  • {rec}")
    
    print("\n6. Performance Warnings Demo")
    print("-" * 30)
    
    # Test performance warnings
    monitor.display_performance_warnings(fast_config)
    monitor.display_performance_warnings(quality_config)
    
    print("\nEnhanced Performance Monitor Demo Complete!")


if __name__ == "__main__":
    # Run tests
    print("Running Enhanced Performance Monitor Tests...")
    unittest.main(argv=[''], exit=False, verbosity=2)
    
    print("\n" + "=" * 60)
    
    # Run demo
    run_enhanced_performance_monitor_demo()