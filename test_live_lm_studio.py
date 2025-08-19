#!/usr/bin/env python3
"""
Test LM Studio integration with actual loaded models.
"""

import asyncio
import logging
from lm_studio_detector import LMStudioModelDetector
from model_config import ModelRegistry

# Configure logging to see what's happening
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')


async def test_with_real_models():
    """Test with actual models loaded in LM Studio."""
    print("🧪 Testing LM Studio Integration with Real Models")
    print("=" * 60)
    
    async with LMStudioModelDetector() as detector:
        # Test connection
        print("1. Testing connection...")
        is_connected = await detector.test_connection()
        print(f"   Connected: {'✅' if is_connected else '❌'}")
        
        if not is_connected:
            print(f"   Error: {detector.connection.connection_error}")
            return
        
        # Get available models
        print("\n2. Getting available models...")
        models = await detector.get_available_models()
        print(f"   Found {len(models)} models")
        
        # Show first few models with details
        print("\n3. Model details (first 5):")
        for i, model in enumerate(models[:5]):
            print(f"\n   Model {i+1}: {model.id}")
            if model.inferred_info:
                info = model.inferred_info
                print(f"      Size: {info.size.value}")
                print(f"      Memory: {info.memory_mb}MB")
                print(f"      Speed: {info.speed.value}")
                print(f"      Architecture: {info.performance_notes[0] if info.performance_notes else 'Unknown'}")
        
        # Test validation with a real model
        if models:
            test_model = models[0].id
            print(f"\n4. Testing validation with: {test_model}")
            
            status, error = await detector.validate_model(test_model)
            print(f"   Status: {status.value}")
            if error:
                print(f"   Error: {error}")
            else:
                print("   ✅ Model is responsive!")
            
            # Get comprehensive status
            status_info = await detector.get_model_status(test_model)
            print(f"   Response time: {status_info.get('response_time_ms', 'N/A')}ms")
        
        # Test fallback suggestions
        print("\n5. Testing fallback suggestions...")
        if models:
            # Test with a non-existent model
            fallbacks = detector.get_fallback_models("non-existent-model")
            print(f"   Fallbacks for 'non-existent-model': {fallbacks[:3]}")
        
        # Create validation result
        print("\n6. Creating validation result...")
        if models:
            validation_result = await detector.create_validation_result(models[0].id)
            print(f"   {validation_result.get_summary()}")
            
            if validation_result.recommendations:
                print("   Recommendations:")
                for rec in validation_result.recommendations[:3]:
                    print(f"     • {rec}")


async def test_registry_integration():
    """Test ModelRegistry integration."""
    print("\n🔗 Testing ModelRegistry Integration")
    print("=" * 50)
    
    registry = ModelRegistry()
    
    print("Before integration:")
    gen_models_before = registry.get_models_by_type("generation")
    print(f"  Generation models: {len(gen_models_before)}")
    
    # Integrate LM Studio models
    print("\nIntegrating LM Studio models...")
    result = await registry.integrate_lm_studio_models()
    
    print(f"Integration result:")
    print(f"  Success: {'✅' if result['success'] else '❌'}")
    print(f"  Models added: {result['models_added']}")
    print(f"  Models updated: {result['models_updated']}")
    print(f"  Total LM models: {result['total_lm_models']}")
    
    if result['success']:
        gen_models_after = registry.get_models_by_type("generation")
        print(f"\nAfter integration:")
        print(f"  Generation models: {len(gen_models_after)}")
        
        # Show some of the new models
        new_models = [name for name in gen_models_after.keys() if name not in gen_models_before.keys()]
        print(f"  New models added: {len(new_models)}")
        
        if new_models:
            print("  Sample new models:")
            for model_name in new_models[:5]:
                info = gen_models_after[model_name]
                print(f"    • {model_name}: {info.size.value}, {info.memory_mb}MB")
        
        # Test model status checking
        if new_models:
            test_model = new_models[0]
            print(f"\nTesting status check for: {test_model}")
            status = await registry.get_lm_studio_model_status(test_model)
            print(f"  Status: {status['status']}")
            print(f"  Responsive: {'✅' if status.get('is_responsive') else '❌'}")
            
            # Test fallback suggestions
            fallbacks = registry.get_lm_studio_fallback_models(test_model)
            if fallbacks:
                print(f"  Fallback models: {fallbacks[:3]}")


async def main():
    """Main test function."""
    try:
        await test_with_real_models()
        await test_registry_integration()
        
        print("\n✅ All tests completed successfully!")
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())