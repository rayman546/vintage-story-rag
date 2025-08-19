#!/usr/bin/env python3
"""
Test script for LM Studio Model Detection and Validation System

This script demonstrates the functionality of the LMStudioModelDetector class
and its integration with the ModelRegistry system.
"""

import asyncio
import logging
import sys
from typing import Dict, Any

from lm_studio_detector import (
    LMStudioModelDetector, 
    detect_lm_studio_models, 
    validate_lm_studio_model,
    test_lm_studio_connection
)
from model_config import ModelRegistry


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


async def test_connection_functionality():
    """Test basic connection functionality."""
    print("🔌 Testing LM Studio Connection")
    print("=" * 50)
    
    # Test with default URL
    connection_info = await test_lm_studio_connection()
    
    print(f"Connection URL: {connection_info['url']}")
    print(f"Is Connected: {'✅' if connection_info['is_connected'] else '❌'}")
    
    if not connection_info['is_connected']:
        print(f"Error: {connection_info['error']}")
        print("\n⚠️  Make sure LM Studio is running and has the API server enabled")
        return False
    
    print("✅ Connection successful!")
    return True


async def test_model_detection():
    """Test model detection functionality."""
    print("\n🔍 Testing Model Detection")
    print("=" * 50)
    
    models = await detect_lm_studio_models()
    
    if not models:
        print("❌ No models detected in LM Studio")
        print("💡 Make sure you have models loaded in LM Studio")
        return []
    
    print(f"📊 Detected {len(models)} model(s):")
    
    for i, model in enumerate(models, 1):
        print(f"\n{i}. Model: {model['id']}")
        print(f"   Status: {model['status']}")
        print(f"   Responsive: {'✅' if model['is_responsive'] else '❌'}")
        
        if model['inferred_info']:
            info = model['inferred_info']
            print(f"   Size: {info['size']}")
            print(f"   Memory: {info['memory_mb']}MB")
            print(f"   Architecture: {info.get('description', 'Unknown')}")
    
    return models


async def test_model_validation(models):
    """Test model validation functionality."""
    if not models:
        return
    
    print("\n✅ Testing Model Validation")
    print("=" * 50)
    
    # Test validation for each detected model
    for model in models[:3]:  # Test first 3 models
        model_id = model['id']
        print(f"\n🔍 Validating model: {model_id}")
        
        validation_info = await validate_lm_studio_model(model_id)
        
        print(f"   Status: {validation_info['status']}")
        print(f"   Responsive: {'✅' if validation_info['is_responsive'] else '❌'}")
        
        if validation_info['response_time_ms']:
            print(f"   Response Time: {validation_info['response_time_ms']:.1f}ms")
        
        if validation_info['error_message']:
            print(f"   Error: {validation_info['error_message']}")


async def test_detector_class():
    """Test the LMStudioModelDetector class directly."""
    print("\n🧪 Testing LMStudioModelDetector Class")
    print("=" * 50)
    
    async with LMStudioModelDetector() as detector:
        # Test connection
        print("Testing connection...")
        is_connected = await detector.test_connection()
        print(f"Connected: {'✅' if is_connected else '❌'}")
        
        if not is_connected:
            print(f"Connection error: {detector.connection.connection_error}")
            return
        
        # Get models
        print("\nGetting available models...")
        models = await detector.get_available_models()
        print(f"Found {len(models)} models")
        
        if models:
            # Test validation for first model
            first_model = models[0]
            print(f"\nTesting validation for: {first_model.id}")
            
            status, error = await detector.validate_model(first_model.id)
            print(f"Status: {status.value}")
            if error:
                print(f"Error: {error}")
            
            # Get comprehensive status
            status_info = await detector.get_model_status(first_model.id)
            print(f"Comprehensive status: {status_info}")
            
            # Test fallback models
            fallbacks = detector.get_fallback_models(first_model.id)
            if fallbacks:
                print(f"Fallback models: {fallbacks}")
            
            # Create validation result
            validation_result = await detector.create_validation_result(first_model.id)
            print(f"\nValidation Summary: {validation_result.get_summary()}")
            
            if validation_result.recommendations:
                print("Recommendations:")
                for rec in validation_result.recommendations:
                    print(f"  • {rec}")


async def test_registry_integration():
    """Test integration with ModelRegistry."""
    print("\n🔗 Testing ModelRegistry Integration")
    print("=" * 50)
    
    registry = ModelRegistry()
    
    # Test LM Studio integration
    print("Integrating LM Studio models with registry...")
    integration_result = await registry.integrate_lm_studio_models()
    
    print(f"Integration Success: {'✅' if integration_result['success'] else '❌'}")
    print(f"Models Added: {integration_result['models_added']}")
    print(f"Models Updated: {integration_result['models_updated']}")
    
    if not integration_result['success']:
        print(f"Error: {integration_result['error']}")
        return
    
    # Show all generation models (including LM Studio models)
    print("\nAll generation models in registry:")
    generation_models = registry.get_models_by_type("generation")
    
    for name, info in generation_models.items():
        print(f"  • {name}: {info.size.value}, {info.memory_mb}MB")
    
    # Test model status checking
    if generation_models:
        first_model_name = list(generation_models.keys())[0]
        print(f"\nChecking status of: {first_model_name}")
        
        status = await registry.get_lm_studio_model_status(first_model_name)
        print(f"Status: {status}")
        
        # Test fallback models
        fallbacks = registry.get_lm_studio_fallback_models(first_model_name)
        if fallbacks:
            print(f"Fallback models: {fallbacks}")


async def test_error_handling():
    """Test error handling with invalid configurations."""
    print("\n🚨 Testing Error Handling")
    print("=" * 50)
    
    # Test with invalid URL
    print("Testing with invalid LM Studio URL...")
    invalid_connection = await test_lm_studio_connection("http://invalid-url:9999/v1")
    print(f"Expected failure: {'✅' if not invalid_connection['is_connected'] else '❌'}")
    print(f"Error message: {invalid_connection['error']}")
    
    # Test model validation with invalid model
    print("\nTesting validation of non-existent model...")
    async with LMStudioModelDetector() as detector:
        if await detector.test_connection():
            status, error = await detector.validate_model("non-existent-model")
            print(f"Status: {status.value}")
            print(f"Error: {error}")


async def main():
    """Main test function."""
    print("🧪 LM Studio Model Detection Test Suite")
    print("=" * 60)
    
    try:
        # Test basic connection
        is_connected = await test_connection_functionality()
        
        if is_connected:
            # Test model detection
            models = await test_model_detection()
            
            # Test model validation
            await test_model_validation(models)
            
            # Test detector class
            await test_detector_class()
            
            # Test registry integration
            await test_registry_integration()
        
        # Test error handling (always run)
        await test_error_handling()
        
        print("\n✅ Test suite completed!")
        
    except KeyboardInterrupt:
        print("\n⚠️  Test interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Test suite failed: {e}")
        print(f"\n❌ Test suite failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    # Run the test suite
    asyncio.run(main())