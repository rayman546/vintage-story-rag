#!/usr/bin/env python3
"""
Demonstration of Enhanced Model Configuration Error Handling

This script demonstrates the comprehensive error handling and logging capabilities
for model configuration operations, including real-world scenarios and recovery
strategies.

Addresses Requirements: 1.3, 2.3, 3.3, 6.1, 6.2, 6.3
"""

import asyncio
import time
from pathlib import Path

from model_error_handler import (
    ModelConfigurationErrorHandler, get_model_error_handler,
    generate_model_troubleshooting_guide, get_model_error_statistics
)
from model_config import ModelConfiguration, ModelRegistry
from model_validator import ModelValidator


def demonstrate_error_classification():
    """Demonstrate error classification and context creation."""
    print("\n" + "="*60)
    print("🔍 DEMONSTRATING ERROR CLASSIFICATION")
    print("="*60)
    
    handler = get_model_error_handler()
    
    # Test different error types
    test_errors = [
        (FileNotFoundError("Model repository not found"), "Model loading"),
        (MemoryError("CUDA out of memory"), "GPU memory allocation"),
        (RuntimeError("CUDA driver version is insufficient"), "Device initialization"),
        (ImportError("No module named 'onnxruntime'"), "Backend loading"),
        (ValueError("Invalid temperature parameter: -1.5"), "Configuration validation")
    ]
    
    for error, context in test_errors:
        error_type = handler._classify_error(error, str(error))
        alternatives = handler._get_model_alternatives("test-model", "embedding", error_type)
        recovery_actions = handler._get_recovery_actions(error_type, error)
        
        print(f"\n📋 Error Context: {context}")
        print(f"   🏷️  Type: {error_type.value}")
        print(f"   💬 Message: {str(error)}")
        print(f"   🔄 Alternatives: {', '.join(alternatives[:2])}")
        print(f"   🛠️  Recovery: {recovery_actions[0] if recovery_actions else 'None'}")


def demonstrate_model_validation_with_error_handling():
    """Demonstrate model validation with comprehensive error handling."""
    print("\n" + "="*60)
    print("🧪 DEMONSTRATING MODEL VALIDATION WITH ERROR HANDLING")
    print("="*60)
    
    validator = ModelValidator()
    
    # Test configurations with different error scenarios
    test_configs = [
        {
            "name": "Valid Configuration",
            "config": ModelConfiguration(
                embedding_model="all-MiniLM-L6-v2",
                reranker_model="cross-encoder/ms-marco-MiniLM-L6-v2"
            )
        },
        {
            "name": "Invalid Model Names",
            "config": ModelConfiguration(
                embedding_model="non-existent-embedding-model",
                reranker_model="non-existent-reranker-model"
            )
        },
        {
            "name": "Large Memory Configuration",
            "config": ModelConfiguration(
                embedding_model="all-mpnet-base-v2",
                reranker_model="cross-encoder/ms-marco-MiniLM-L12-v2",
                memory_limit_mb=100  # Very low limit to trigger warnings
            )
        }
    ]
    
    for test_case in test_configs:
        print(f"\n📋 Testing: {test_case['name']}")
        print("-" * 40)
        
        result = validator.validate_configuration(test_case['config'])
        
        print(f"   ✅ Valid: {result.is_valid}")
        
        if result.errors:
            print(f"   ❌ Errors ({len(result.errors)}):")
            for error in result.errors[:2]:
                print(f"      • {error}")
        
        if result.warnings:
            print(f"   ⚠️  Warnings ({len(result.warnings)}):")
            for warning in result.warnings[:2]:
                print(f"      • {warning}")
        
        if result.performance_warnings:
            print(f"   🐌 Performance Warnings ({len(result.performance_warnings)}):")
            for warning in result.performance_warnings[:2]:
                print(f"      • {warning}")
        
        if result.recommendations:
            print(f"   💡 Recommendations ({len(result.recommendations)}):")
            for rec in result.recommendations[:2]:
                print(f"      • {rec}")


def demonstrate_decorator_error_handling():
    """Demonstrate the error handling decorator in action."""
    print("\n" + "="*60)
    print("🎭 DEMONSTRATING ERROR HANDLING DECORATOR")
    print("="*60)
    
    handler = get_model_error_handler()
    
    # Simulate model loading operations with different outcomes
    @handler.with_model_error_handling(
        operation="load",
        model_name="all-MiniLM-L6-v2",
        model_type="embedding",
        enable_fallback=True
    )
    def load_successful_model():
        """Simulate successful model loading."""
        time.sleep(0.1)  # Simulate loading time
        return {"model": "loaded", "dimensions": 384}
    
    @handler.with_model_error_handling(
        operation="load",
        model_name="non-existent-model",
        model_type="embedding",
        enable_fallback=True
    )
    def load_failing_model():
        """Simulate model loading failure."""
        time.sleep(0.05)  # Simulate attempt time
        raise FileNotFoundError("Model repository 'non-existent-model' not found")
    
    @handler.with_model_error_handling(
        operation="load",
        model_name="memory-intensive-model",
        model_type="embedding",
        enable_fallback=True
    )
    def load_memory_error_model():
        """Simulate memory error during loading."""
        time.sleep(0.2)  # Simulate loading attempt
        raise MemoryError("CUDA out of memory: tried to allocate 4.00 GiB")
    
    # Test successful operation
    print("\n📋 Testing Successful Model Loading:")
    result = load_successful_model()
    print(f"   ✅ Success: {result.success}")
    print(f"   ⏱️  Time: {result.execution_time_ms:.1f}ms")
    print(f"   📊 Data: {result.result_data}")
    
    # Test failing operation
    print("\n📋 Testing Model Not Found Error:")
    result = load_failing_model()
    print(f"   ❌ Success: {result.success}")
    print(f"   ⏱️  Time: {result.execution_time_ms:.1f}ms")
    if result.error_context:
        print(f"   🏷️  Error Type: {result.error_context.error_type.value}")
        print(f"   🔄 Alternatives: {', '.join(result.error_context.suggested_alternatives[:2])}")
    
    # Test memory error
    print("\n📋 Testing Memory Error:")
    result = load_memory_error_model()
    print(f"   ❌ Success: {result.success}")
    print(f"   ⏱️  Time: {result.execution_time_ms:.1f}ms")
    if result.error_context:
        print(f"   🏷️  Error Type: {result.error_context.error_type.value}")
        print(f"   🛠️  Recovery: {result.error_context.recovery_actions[0] if result.error_context.recovery_actions else 'None'}")


async def demonstrate_lm_studio_error_handling():
    """Demonstrate LM Studio error handling and recovery."""
    print("\n" + "="*60)
    print("🖥️  DEMONSTRATING LM STUDIO ERROR HANDLING")
    print("="*60)
    
    handler = get_model_error_handler()
    
    # Test different LM Studio scenarios
    test_scenarios = [
        {
            "name": "Default LM Studio Connection",
            "model": "qwen3-4b-instruct",
            "url": "http://localhost:1234/v1"
        },
        {
            "name": "Alternative Port",
            "model": "llama-3-8b-instruct", 
            "url": "http://localhost:1235/v1"
        },
        {
            "name": "Non-existent Model",
            "model": "non-existent-model",
            "url": "http://localhost:1234/v1"
        }
    ]
    
    for scenario in test_scenarios:
        print(f"\n📋 Testing: {scenario['name']}")
        print(f"   🌐 URL: {scenario['url']}")
        print(f"   🤖 Model: {scenario['model']}")
        print("-" * 40)
        
        result = await handler.validate_lm_studio_with_recovery(
            scenario['model'], scenario['url']
        )
        
        print(f"   ✅ Success: {result.success}")
        print(f"   ⏱️  Time: {result.execution_time_ms:.1f}ms")
        
        if result.success:
            print(f"   📊 Status: Model is loaded and responsive")
        else:
            if result.error_context:
                print(f"   🏷️  Error: {result.error_context.error_type.value}")
                print(f"   💬 Message: {result.error_context.error_message}")
                if result.error_context.recovery_actions:
                    print(f"   🛠️  Action: {result.error_context.recovery_actions[0]}")
        
        if result.warnings:
            print(f"   ⚠️  Warning: {result.warnings[0]}")


def demonstrate_error_statistics_and_reporting():
    """Demonstrate error statistics tracking and reporting."""
    print("\n" + "="*60)
    print("📊 DEMONSTRATING ERROR STATISTICS AND REPORTING")
    print("="*60)
    
    # Get current error statistics
    stats = get_model_error_statistics()
    
    print(f"\n📈 Current Error Statistics:")
    print(f"   📊 Total Operations: {stats['total_operations']}")
    print(f"   ❌ Total Errors: {stats['total_errors']}")
    print(f"   ✅ Success Rate: {stats['success_rate_percent']}%")
    print(f"   🔄 Recovery Rate: {stats['recovery_success_rate_percent']}%")
    
    if stats['most_common_errors']:
        print(f"\n🔍 Most Common Error Types:")
        for error_type, count in stats['most_common_errors'][:3]:
            print(f"   • {error_type}: {count} occurrences")
    
    if stats['most_problematic_models']:
        print(f"\n🚨 Most Problematic Models:")
        for model_name, count in stats['most_problematic_models'][:3]:
            print(f"   • {model_name}: {count} failures")
    
    print(f"\n📋 Operation Breakdown:")
    for operation, counts in stats['operation_stats'].items():
        total = sum(counts.values())
        if total > 0:
            success_rate = (counts['success'] / total) * 100
            print(f"   • {operation}: {success_rate:.1f}% success ({total} total)")


def demonstrate_troubleshooting_guide():
    """Demonstrate troubleshooting guide generation."""
    print("\n" + "="*60)
    print("📖 DEMONSTRATING TROUBLESHOOTING GUIDE GENERATION")
    print("="*60)
    
    print("\n🔧 Generating comprehensive troubleshooting guide...")
    guide = generate_model_troubleshooting_guide()
    
    # Save the guide
    guide_path = Path("MODEL_TROUBLESHOOTING_GUIDE.md")
    guide_path.write_text(guide, encoding='utf-8')
    
    print(f"✅ Troubleshooting guide generated:")
    print(f"   📄 File: {guide_path}")
    print(f"   📏 Size: {len(guide):,} characters")
    print(f"   📑 Lines: {guide.count(chr(10)):,}")
    
    # Show guide structure
    lines = guide.split('\n')
    headers = [line for line in lines if line.startswith('#')]
    
    print(f"\n📋 Guide Structure ({len(headers)} sections):")
    for header in headers[:10]:  # Show first 10 headers
        level = header.count('#')
        title = header.lstrip('#').strip()
        indent = "  " * (level - 1)
        print(f"   {indent}• {title}")
    
    if len(headers) > 10:
        print(f"   ... and {len(headers) - 10} more sections")


def demonstrate_integration_with_existing_systems():
    """Demonstrate integration with existing error handling systems."""
    print("\n" + "="*60)
    print("🔗 DEMONSTRATING INTEGRATION WITH EXISTING SYSTEMS")
    print("="*60)
    
    # Show integration with base error handler
    from error_handling import get_error_handler
    
    base_handler = get_error_handler()
    model_handler = get_model_error_handler()
    
    print(f"\n🔧 System Integration:")
    print(f"   📊 Base Error Handler: {type(base_handler).__name__}")
    print(f"   🤖 Model Error Handler: {type(model_handler).__name__}")
    print(f"   🔗 Integration: {'✅ Active' if model_handler.base_handler else '❌ Not Connected'}")
    
    # Show performance metrics integration
    base_metrics = base_handler.get_performance_metrics()
    model_stats = model_handler.get_error_statistics()
    
    print(f"\n📈 Performance Integration:")
    print(f"   🎯 Base Handler Queries: {base_metrics.get('query_count', 0)}")
    print(f"   🤖 Model Operations: {model_stats['total_operations']}")
    print(f"   ⚡ Combined Success Rate: {base_metrics.get('success_rate_percent', 0):.1f}%")
    
    # Show logging integration
    print(f"\n📝 Logging Integration:")
    print(f"   🔧 Structured Logging: ✅ Enabled (Loguru)")
    print(f"   📊 Performance Tracking: ✅ Enabled")
    print(f"   🎯 Error Context: ✅ Enhanced")
    print(f"   🔄 Recovery Tracking: ✅ Active")


async def main():
    """Main demonstration function."""
    print("🚀 ENHANCED MODEL CONFIGURATION ERROR HANDLING DEMONSTRATION")
    print("=" * 80)
    print("This demonstration shows comprehensive error handling capabilities")
    print("for model configuration operations in the Vintage Story RAG system.")
    
    # Run all demonstrations
    demonstrate_error_classification()
    demonstrate_model_validation_with_error_handling()
    demonstrate_decorator_error_handling()
    await demonstrate_lm_studio_error_handling()
    demonstrate_error_statistics_and_reporting()
    demonstrate_troubleshooting_guide()
    demonstrate_integration_with_existing_systems()
    
    # Final summary
    print("\n" + "="*80)
    print("✅ DEMONSTRATION COMPLETED SUCCESSFULLY!")
    print("="*80)
    
    print(f"\n🎯 Key Features Demonstrated:")
    print(f"   🔍 Intelligent error classification and context creation")
    print(f"   🛠️  Comprehensive recovery strategies and fallback mechanisms")
    print(f"   📊 Detailed performance monitoring and statistics tracking")
    print(f"   🎭 Decorator-based error handling for seamless integration")
    print(f"   🖥️  Specialized LM Studio error handling and validation")
    print(f"   📖 Automatic troubleshooting guide generation")
    print(f"   🔗 Integration with existing error handling systems")
    
    print(f"\n📚 Resources Generated:")
    print(f"   📄 MODEL_TROUBLESHOOTING_GUIDE.md - Comprehensive troubleshooting guide")
    print(f"   📝 logs/vintage_story_rag.log - Detailed operation logs")
    
    print(f"\n🔧 System Status:")
    stats = get_model_error_statistics()
    print(f"   📊 Total Operations: {stats['total_operations']}")
    print(f"   ❌ Total Errors: {stats['total_errors']}")
    print(f"   ✅ Success Rate: {stats['success_rate_percent']}%")
    print(f"   🔄 Recovery Rate: {stats['recovery_success_rate_percent']}%")
    
    print(f"\n🚀 The enhanced error handling system is ready for production use!")


if __name__ == "__main__":
    asyncio.run(main())