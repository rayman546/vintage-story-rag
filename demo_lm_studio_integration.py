#!/usr/bin/env python3
"""
Demo script showing LM Studio integration with ModelRegistry

This script demonstrates how the LM Studio model detection integrates
with the existing ModelRegistry system to provide real-time model availability.
"""

import asyncio
import logging
from model_config import ModelRegistry
from lm_studio_detector import LMStudioModelDetector


async def demo_integration():
    """Demonstrate LM Studio integration with ModelRegistry."""
    print("🚀 LM Studio Integration Demo")
    print("=" * 50)
    
    # Initialize registry
    registry = ModelRegistry()
    
    print("📋 Initial Registry State:")
    print(f"  Embedding models: {len(registry.get_models_by_type('embedding'))}")
    print(f"  Reranking models: {len(registry.get_models_by_type('reranker'))}")
    print(f"  Generation models: {len(registry.get_models_by_type('generation'))}")
    
    # Show initial generation models
    initial_gen_models = registry.get_models_by_type("generation")
    print(f"\n📝 Initial generation models:")
    for name in initial_gen_models.keys():
        print(f"  • {name}")
    
    print("\n🔌 Testing LM Studio Connection...")
    
    # Test LM Studio integration
    integration_result = await registry.integrate_lm_studio_models()
    
    if integration_result['success']:
        print("✅ LM Studio integration successful!")
        print(f"  Models added: {integration_result['models_added']}")
        print(f"  Models updated: {integration_result['models_updated']}")
        print(f"  Total LM Studio models: {integration_result['total_lm_models']}")
        
        # Show updated generation models
        updated_gen_models = registry.get_models_by_type("generation")
        print(f"\n📝 Updated generation models ({len(updated_gen_models)}):")
        for name, info in updated_gen_models.items():
            print(f"  • {name}: {info.size.value}, {info.memory_mb}MB")
        
        # Demonstrate model status checking
        if updated_gen_models:
            first_model = list(updated_gen_models.keys())[0]
            print(f"\n🔍 Checking status of '{first_model}':")
            
            status = await registry.get_lm_studio_model_status(first_model)
            print(f"  Status: {status['status']}")
            print(f"  Responsive: {'✅' if status.get('is_responsive') else '❌'}")
            
            if status.get('response_time_ms'):
                print(f"  Response time: {status['response_time_ms']:.1f}ms")
            
            # Show fallback models
            fallbacks = registry.get_lm_studio_fallback_models(first_model)
            if fallbacks:
                print(f"  Fallback models: {', '.join(fallbacks)}")
    
    else:
        print("❌ LM Studio integration failed!")
        print(f"  Error: {integration_result['error']}")
        print("\n💡 Troubleshooting tips:")
        print("  • Make sure LM Studio is running")
        print("  • Enable the API server in LM Studio settings")
        print("  • Load at least one model in LM Studio")
        print("  • Check that the API server is accessible at http://localhost:1234")


async def demo_direct_detection():
    """Demonstrate direct LM Studio model detection."""
    print("\n🔍 Direct LM Studio Detection Demo")
    print("=" * 50)
    
    try:
        async with LMStudioModelDetector() as detector:
            # Test connection
            print("Testing connection...")
            is_connected = await detector.test_connection()
            
            if not is_connected:
                print(f"❌ Connection failed: {detector.connection.connection_error}")
                return
            
            print("✅ Connected to LM Studio!")
            
            # Get available models
            models = await detector.get_available_models()
            print(f"\n📊 Found {len(models)} model(s):")
            
            for model in models:
                print(f"\n  Model: {model.id}")
                print(f"  Status: {model.status.value}")
                
                if model.inferred_info:
                    info = model.inferred_info
                    print(f"  Size: {info.size.value}")
                    print(f"  Memory: {info.memory_mb}MB")
                    print(f"  Speed: {info.speed.value}")
                    
                    if info.performance_notes:
                        print(f"  Notes: {info.performance_notes[0]}")
                
                # Test validation
                status, error = await detector.validate_model(model.id)
                print(f"  Validation: {status.value}")
                if error:
                    print(f"  Error: {error}")
    
    except Exception as e:
        print(f"❌ Detection failed: {e}")


async def main():
    """Main demo function."""
    # Configure logging
    logging.basicConfig(level=logging.WARNING)  # Reduce noise
    
    try:
        await demo_integration()
        await demo_direct_detection()
        
        print("\n✅ Demo completed successfully!")
        
    except KeyboardInterrupt:
        print("\n⚠️  Demo interrupted by user")
    except Exception as e:
        print(f"\n❌ Demo failed: {e}")


if __name__ == "__main__":
    asyncio.run(main())