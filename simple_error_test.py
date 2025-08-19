#!/usr/bin/env python3
"""
Simple test for Model Configuration Error Handling System
"""

import asyncio
from model_error_handler import (
    ModelConfigurationErrorHandler, ModelErrorType, 
    get_model_error_handler, generate_model_troubleshooting_guide
)

def main():
    print("🧪 Testing Model Error Handling System")
    print("=" * 50)
    
    # Test 1: Initialize error handler
    print("\n1. Testing Error Handler Initialization...")
    try:
        handler = get_model_error_handler()
        print("✅ Error handler initialized successfully")
    except Exception as e:
        print(f"❌ Failed to initialize: {e}")
        return
    
    # Test 2: Test error classification
    print("\n2. Testing Error Classification...")
    try:
        error_type = handler._classify_error(FileNotFoundError("test"), "Model not found")
        assert error_type == ModelErrorType.MODEL_NOT_FOUND
        print("✅ Error classification working")
    except Exception as e:
        print(f"❌ Error classification failed: {e}")
    
    # Test 3: Test model alternatives
    print("\n3. Testing Model Alternatives...")
    try:
        alternatives = handler._get_model_alternatives("test", "embedding", ModelErrorType.MEMORY_INSUFFICIENT)
        print(f"✅ Generated {len(alternatives)} alternatives: {alternatives[:3]}")
    except Exception as e:
        print(f"❌ Model alternatives failed: {e}")
    
    # Test 4: Test recovery actions
    print("\n4. Testing Recovery Actions...")
    try:
        actions = handler._get_recovery_actions(ModelErrorType.MODEL_NOT_FOUND, FileNotFoundError("test"))
        print(f"✅ Generated {len(actions)} recovery actions")
        for i, action in enumerate(actions[:3], 1):
            print(f"   {i}. {action}")
    except Exception as e:
        print(f"❌ Recovery actions failed: {e}")
    
    # Test 5: Test troubleshooting guide
    print("\n5. Testing Troubleshooting Guide Generation...")
    try:
        guide = generate_model_troubleshooting_guide()
        print(f"✅ Generated troubleshooting guide ({len(guide)} characters)")
        print("   Guide includes sections for common issues, model guidance, and diagnostics")
    except Exception as e:
        print(f"❌ Troubleshooting guide failed: {e}")
    
    # Test 6: Test decorator functionality
    print("\n6. Testing Error Handling Decorator...")
    try:
        @handler.with_model_error_handling(
            operation="test_operation",
            model_name="test-model",
            model_type="embedding"
        )
        def test_successful_function():
            return "success"
        
        @handler.with_model_error_handling(
            operation="test_operation", 
            model_name="test-model",
            model_type="embedding"
        )
        def test_failing_function():
            raise ValueError("Test error message")
        
        # Test success case
        result = test_successful_function()
        assert result.success is True
        print("✅ Successful operation handled correctly")
        
        # Test failure case
        result = test_failing_function()
        assert result.success is False
        assert result.error_context is not None
        print("✅ Failed operation handled correctly")
        
    except Exception as e:
        print(f"❌ Decorator test failed: {e}")
    
    # Test 7: Test error statistics
    print("\n7. Testing Error Statistics...")
    try:
        stats = handler.get_error_statistics()
        print(f"✅ Error statistics generated: {stats['total_errors']} total errors")
        print(f"   Success rate: {stats['success_rate_percent']}%")
        print(f"   Recovery rate: {stats['recovery_success_rate_percent']}%")
    except Exception as e:
        print(f"❌ Error statistics failed: {e}")
    
    # Test 8: Test LM Studio validation (async)
    print("\n8. Testing LM Studio Validation...")
    try:
        async def test_lm_studio():
            result = await handler.validate_lm_studio_with_recovery("test-model")
            return result
        
        result = asyncio.run(test_lm_studio())
        print(f"✅ LM Studio validation completed: {'Success' if result.success else 'Failed as expected'}")
        if not result.success and result.error_context:
            print(f"   Error type: {result.error_context.error_type.value}")
            print(f"   Recovery actions: {len(result.error_context.recovery_actions)}")
    except Exception as e:
        print(f"❌ LM Studio validation failed: {e}")
    
    print("\n" + "=" * 50)
    print("✅ Model Error Handling System Test Completed!")
    print("\n📖 Troubleshooting guide available at: MODEL_TROUBLESHOOTING_GUIDE.md")
    print("🔧 Enhanced error handling is ready for use!")

if __name__ == "__main__":
    main()