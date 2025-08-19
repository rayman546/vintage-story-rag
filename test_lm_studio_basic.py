#!/usr/bin/env python3
"""
Basic test for LM Studio detector functionality without requiring LM Studio to be running.

This test verifies the core functionality of the LMStudioModelDetector class
including model metadata inference and error handling.
"""

import asyncio
from lm_studio_detector import LMStudioModelDetector, ModelStatus
from model_config import ModelRegistry


def test_model_inference():
    """Test model metadata inference functionality."""
    print("🧠 Testing Model Metadata Inference")
    print("=" * 50)
    
    detector = LMStudioModelDetector()
    
    # Test various model names
    test_models = [
        "qwen3-4b-instruct",
        "llama-7b-chat",
        "mistral-7b-instruct",
        "phi-3-mini",
        "gemma-2b",
        "codellama-13b",
        "unknown-model-name"
    ]
    
    for model_name in test_models:
        print(f"\n📝 Model: {model_name}")
        
        inferred_info = detector._infer_model_metadata(model_name)
        
        print(f"   Size: {inferred_info.size.value}")
        print(f"   Speed: {inferred_info.speed.value}")
        print(f"   Memory: {inferred_info.memory_mb}MB")
        print(f"   Description: {inferred_info.description}")
        
        if inferred_info.performance_notes:
            print(f"   Notes: {inferred_info.performance_notes[0]}")


def test_fallback_logic():
    """Test fallback model logic."""
    print("\n🔄 Testing Fallback Logic")
    print("=" * 50)
    
    detector = LMStudioModelDetector()
    
    # Simulate some cached models
    from lm_studio_detector import LMStudioModel
    
    # Create mock models
    mock_models = [
        LMStudioModel(id="qwen3-4b-instruct", is_responsive=True, response_time_ms=500.0),
        LMStudioModel(id="llama-7b-chat", is_responsive=True, response_time_ms=800.0),
        LMStudioModel(id="mistral-7b-instruct", is_responsive=False),
        LMStudioModel(id="phi-3-mini", is_responsive=True, response_time_ms=200.0),
    ]
    
    # Add to cache
    for model in mock_models:
        detector._model_cache[model.id] = model
    
    # Test fallback suggestions
    preferred_model = "unavailable-model"
    fallbacks = detector.get_fallback_models(preferred_model)
    
    print(f"Preferred model: {preferred_model}")
    print(f"Fallback suggestions: {fallbacks}")
    
    # Test with similar architecture
    preferred_model = "qwen3-7b-instruct"  # Similar to qwen3-4b-instruct
    fallbacks = detector.get_fallback_models(preferred_model)
    
    print(f"\nPreferred model: {preferred_model}")
    print(f"Fallback suggestions: {fallbacks}")


async def test_error_handling():
    """Test error handling functionality."""
    print("\n🚨 Testing Error Handling")
    print("=" * 50)
    
    # Test with invalid URL
    detector = LMStudioModelDetector("http://invalid-url:9999/v1")
    
    async with detector:
        # Test connection failure
        print("Testing connection to invalid URL...")
        is_connected = await detector.test_connection()
        print(f"Connection result: {'✅' if is_connected else '❌'}")
        print(f"Error message: {detector.connection.connection_error}")
        
        # Test model validation with connection failure
        print("\nTesting model validation with connection failure...")
        status, error = await detector.validate_model("test-model")
        print(f"Validation status: {status.value}")
        print(f"Error message: {error}")
        
        # Test validation result creation
        print("\nTesting validation result creation...")
        validation_result = await detector.create_validation_result("test-model")
        print(f"Validation summary: {validation_result.get_summary()}")
        
        if validation_result.errors:
            print("Errors:")
            for error in validation_result.errors:
                print(f"  • {error}")
        
        if validation_result.recommendations:
            print("Recommendations:")
            for rec in validation_result.recommendations:
                print(f"  • {rec}")


async def test_registry_integration():
    """Test integration with ModelRegistry."""
    print("\n🔗 Testing Registry Integration")
    print("=" * 50)
    
    registry = ModelRegistry()
    
    # Test integration with invalid URL (should handle gracefully)
    print("Testing integration with invalid LM Studio URL...")
    result = await registry.integrate_lm_studio_models("http://invalid-url:9999/v1")
    
    print(f"Integration success: {'✅' if result['success'] else '❌'}")
    print(f"Error: {result['error']}")
    print(f"Models added: {result['models_added']}")
    
    # Test model status checking
    print("\nTesting model status checking...")
    status = await registry.get_lm_studio_model_status("test-model", "http://invalid-url:9999/v1")
    print(f"Status result: {status}")
    
    # Test fallback models from registry
    print("\nTesting fallback models from registry...")
    fallbacks = registry.get_lm_studio_fallback_models("unavailable-model")
    print(f"Registry fallbacks: {fallbacks}")


def test_data_structures():
    """Test data structure functionality."""
    print("\n📊 Testing Data Structures")
    print("=" * 50)
    
    from lm_studio_detector import LMStudioModel, LMStudioConnection, ModelStatus
    
    # Test LMStudioModel
    model = LMStudioModel(
        id="test-model",
        status=ModelStatus.LOADED,
        is_responsive=True,
        response_time_ms=150.0
    )
    
    print(f"Model ID: {model.id}")
    print(f"Status: {model.status.value}")
    print(f"Responsive: {model.is_responsive}")
    print(f"Response time: {model.response_time_ms}ms")
    
    # Test LMStudioConnection
    connection = LMStudioConnection(
        url="http://localhost:1234/v1",
        is_connected=True,
        connection_error=None
    )
    
    print(f"\nConnection URL: {connection.url}")
    print(f"Connected: {connection.is_connected}")
    print(f"Error: {connection.connection_error}")


async def main():
    """Main test function."""
    print("🧪 LM Studio Detector Basic Tests")
    print("=" * 60)
    
    try:
        # Test core functionality without requiring LM Studio
        test_model_inference()
        test_fallback_logic()
        test_data_structures()
        
        # Test async functionality
        await test_error_handling()
        await test_registry_integration()
        
        print("\n✅ All basic tests completed successfully!")
        print("\n💡 To test with actual LM Studio:")
        print("   1. Start LM Studio")
        print("   2. Enable API server in settings")
        print("   3. Load at least one model")
        print("   4. Run: python test_lm_studio_detector.py")
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        raise


if __name__ == "__main__":
    asyncio.run(main())