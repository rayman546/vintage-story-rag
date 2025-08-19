#!/usr/bin/env python3
"""
Demonstration of Model Validation and Warning System

This script demonstrates the ModelValidator functionality including:
- Model availability checking
- Performance warning generation
- Compatibility validation
- Recommendation generation

Run this script to see the ModelValidator in action with different configurations.
"""

import logging
import asyncio
from model_validator import ModelValidator, validate_model_configuration
from model_config import ModelConfiguration, ModelBackend


def setup_logging():
    """Set up logging for the demonstration."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )


def print_validation_results(config_name: str, result):
    """Print validation results in a formatted way."""
    print(f"\n{'='*60}")
    print(f"VALIDATION RESULTS: {config_name}")
    print(f"{'='*60}")
    
    print(f"Overall Status: {'✅ VALID' if result.is_valid else '❌ INVALID'}")
    print(f"Summary: {result.get_summary()}")
    
    if result.estimated_total_memory_mb:
        print(f"Estimated Memory Usage: {result.estimated_total_memory_mb}MB")
    
    if result.estimated_total_latency_ms:
        print(f"Estimated Latency: {result.estimated_total_latency_ms:.1f}ms")
    
    print(f"Performance Impact: {result.performance_impact_level}")
    
    # Print validated models
    if result.validated_models:
        print(f"\nModel Validation Status:")
        for model, status in result.validated_models.items():
            status_icon = "✅" if status else "❌"
            print(f"  {status_icon} {model}")
    
    # Print errors
    if result.errors:
        print(f"\n❌ ERRORS ({len(result.errors)}):")
        for error in result.errors:
            print(f"  • {error}")
    
    # Print warnings
    if result.warnings:
        print(f"\n⚠️ WARNINGS ({len(result.warnings)}):")
        for warning in result.warnings:
            print(f"  • {warning}")
    
    # Print performance warnings
    if result.performance_warnings:
        print(f"\n🐌 PERFORMANCE WARNINGS ({len(result.performance_warnings)}):")
        for warning in result.performance_warnings:
            print(f"  • {warning}")
    
    # Print compatibility issues
    if result.compatibility_issues:
        print(f"\n🔧 COMPATIBILITY ISSUES ({len(result.compatibility_issues)}):")
        for issue in result.compatibility_issues:
            print(f"  • {issue}")
    
    # Print resource warnings
    if result.resource_warnings:
        print(f"\n💾 RESOURCE WARNINGS ({len(result.resource_warnings)}):")
        for warning in result.resource_warnings:
            print(f"  • {warning}")
    
    # Print recommendations
    if result.recommendations:
        print(f"\n💡 RECOMMENDATIONS ({len(result.recommendations)}):")
        for rec in result.recommendations:
            print(f"  • {rec}")


def demo_default_configuration():
    """Demonstrate validation with default configuration."""
    print("Testing default configuration...")
    
    config = ModelConfiguration()
    result = validate_model_configuration(config)
    
    print_validation_results("Default Configuration", result)


def demo_high_performance_configuration():
    """Demonstrate validation with high-performance configuration."""
    print("\nTesting high-performance configuration...")
    
    config = ModelConfiguration(
        embedding_model="all-mpnet-base-v2",  # Higher quality model
        reranker_model="cross-encoder/ms-marco-MiniLM-L12-v2",  # Larger reranker
        embedding_device="cuda",  # GPU acceleration
        reranker_device="cuda",
        embedding_backend=ModelBackend.ONNX,  # Optimized backend
        reranker_backend=ModelBackend.ONNX,
        performance_target_ms=50.0  # Strict performance target
    )
    
    result = validate_model_configuration(config)
    print_validation_results("High-Performance Configuration", result)


def demo_memory_constrained_configuration():
    """Demonstrate validation with memory-constrained configuration."""
    print("\nTesting memory-constrained configuration...")
    
    config = ModelConfiguration(
        embedding_model="all-MiniLM-L6-v2",  # Small, efficient model
        reranker_model="cross-encoder/ms-marco-MiniLM-L6-v2",  # Small reranker
        embedding_device="cpu",  # CPU only
        reranker_device="cpu",
        memory_limit_mb=1024,  # Very limited memory
        performance_target_ms=200.0  # Relaxed performance target
    )
    
    result = validate_model_configuration(config)
    print_validation_results("Memory-Constrained Configuration", result)


def demo_invalid_configuration():
    """Demonstrate validation with invalid configuration."""
    print("\nTesting invalid configuration...")
    
    config = ModelConfiguration(
        embedding_model="nonexistent-embedding-model",
        reranker_model="nonexistent-reranker-model",
        embedding_device="cuda",  # May not be available
        reranker_device="cuda",
        embedding_backend=ModelBackend.ONNX,  # May not be installed
        reranker_backend=ModelBackend.OPENVINO,  # May not be installed
        lm_studio_url="http://nonexistent:9999/v1"  # Invalid URL
    )
    
    result = validate_model_configuration(config)
    print_validation_results("Invalid Configuration", result)


def demo_model_availability_checking():
    """Demonstrate individual model availability checking."""
    print("\nTesting individual model availability...")
    
    from model_validator import check_model_availability
    
    # Test known good model
    print("\nChecking all-MiniLM-L6-v2 availability:")
    result = check_model_availability("all-MiniLM-L6-v2", "embedding")
    print(f"Available: {result.is_available}")
    if result.load_time_ms:
        print(f"Load time: {result.load_time_ms:.1f}ms")
    if result.memory_usage_mb:
        print(f"Memory usage: {result.memory_usage_mb}MB")
    if result.error_message:
        print(f"Error: {result.error_message}")
    if result.fallback_suggestions:
        print(f"Fallback suggestions: {', '.join(result.fallback_suggestions)}")
    
    # Test nonexistent model
    print("\nChecking nonexistent model availability:")
    result = check_model_availability("nonexistent-model", "embedding")
    print(f"Available: {result.is_available}")
    if result.error_message:
        print(f"Error: {result.error_message}")
    if result.fallback_suggestions:
        print(f"Fallback suggestions: {', '.join(result.fallback_suggestions)}")


def demo_validator_features():
    """Demonstrate additional validator features."""
    print("\nTesting validator features...")
    
    validator = ModelValidator()
    
    # Show cache stats
    print("\nCache statistics:")
    stats = validator.get_cache_stats()
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    # Test performance profile calculation
    config = ModelConfiguration()
    profile = validator._calculate_performance_profile(config)
    
    print(f"\nPerformance Profile:")
    print(f"  Estimated Latency: {profile.estimated_latency_ms:.1f}ms")
    print(f"  Estimated Memory: {profile.estimated_memory_mb}MB")
    print(f"  Quality Score: {profile.quality_score:.2f}")
    print(f"  Efficiency Score: {profile.efficiency_score:.2f}")
    print(f"  Overall Score: {profile.overall_score:.2f}")
    print(f"  Performance Tier: {profile.performance_tier}")
    print(f"  Meets Target: {profile.meets_target_latency}")
    print(f"  Within Memory Limit: {profile.within_memory_limit}")


def main():
    """Run all demonstrations."""
    setup_logging()
    
    print("🔍 MODEL VALIDATOR DEMONSTRATION")
    print("This demonstration shows the ModelValidator in action with various configurations.")
    print("Note: Some tests may show warnings or errors if models are not available locally.")
    
    try:
        # Run demonstrations
        demo_default_configuration()
        demo_high_performance_configuration()
        demo_memory_constrained_configuration()
        demo_invalid_configuration()
        demo_model_availability_checking()
        demo_validator_features()
        
        print(f"\n{'='*60}")
        print("DEMONSTRATION COMPLETE")
        print(f"{'='*60}")
        print("The ModelValidator provides comprehensive validation including:")
        print("• Model availability checking using sentence-transformers")
        print("• Performance warning generation based on model characteristics")
        print("• Compatibility checking for devices, backends, and vector stores")
        print("• Intelligent recommendation generation for optimal configurations")
        print("• Caching for improved performance")
        print("• Integration with LM Studio for generation model validation")
        
    except KeyboardInterrupt:
        print("\nDemonstration interrupted by user.")
    except Exception as e:
        print(f"\nDemonstration failed with error: {e}")
        logging.exception("Demonstration error")


if __name__ == "__main__":
    main()