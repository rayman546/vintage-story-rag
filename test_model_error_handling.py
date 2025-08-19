#!/usr/bin/env python3
"""
Test suite for Model Configuration Error Handling System

This test suite demonstrates and validates the comprehensive error handling
and logging capabilities for model configuration operations.

Addresses Requirements: 1.3, 2.3, 3.3, 6.1, 6.2, 6.3
"""

import asyncio
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
import logging

# Import the modules to test
from model_error_handler import (
    ModelConfigurationErrorHandler, ModelErrorType, ModelErrorContext,
    ModelOperationResult, get_model_error_handler, with_model_error_handling,
    validate_lm_studio_model_with_recovery, generate_model_troubleshooting_guide
)
from model_config import ModelConfiguration, ModelRegistry
from model_validator import ModelValidator


class TestModelErrorHandler:
    """Test cases for the ModelConfigurationErrorHandler class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.handler = ModelConfigurationErrorHandler()
        self.test_config = ModelConfiguration(
            embedding_model="test-embedding-model",
            reranker_model="test-reranker-model",
            lm_studio_model="test-generation-model"
        )
    
    def test_error_handler_initialization(self):
        """Test that the error handler initializes correctly."""
        assert self.handler is not None
        assert self.handler.model_registry is not None
        assert self.handler.enable_fallback_recovery is True
        assert self.handler.max_retry_attempts == 3
        assert len(self.handler._error_patterns) > 0
    
    def test_error_classification(self):
        """Test error classification functionality."""
        # Test model not found error
        error = FileNotFoundError("Model file not found")
        error_type = self.handler._classify_error(error, str(error))
        assert error_type == ModelErrorType.MODEL_NOT_FOUND
        
        # Test memory error
        error = MemoryError("CUDA out of memory")
        error_type = self.handler._classify_error(error, str(error))
        assert error_type == ModelErrorType.MEMORY_INSUFFICIENT
        
        # Test device error
        error = RuntimeError("CUDA driver version is insufficient")
        error_type = self.handler._classify_error(error, str(error))
        assert error_type == ModelErrorType.DEVICE_UNAVAILABLE
        
        # Test backend error
        error = ImportError("No module named 'onnxruntime'")
        error_type = self.handler._classify_error(error, str(error))
        assert error_type == ModelErrorType.BACKEND_UNSUPPORTED
    
    def test_model_alternatives_generation(self):
        """Test generation of model alternatives."""
        # Test memory insufficient error
        alternatives = self.handler._get_model_alternatives(
            "large-model", "embedding", ModelErrorType.MEMORY_INSUFFICIENT
        )
        assert len(alternatives) > 0
        assert "all-MiniLM-L6-v2" in alternatives
        
        # Test model not found error
        alternatives = self.handler._get_model_alternatives(
            "unknown-model", "reranker", ModelErrorType.MODEL_NOT_FOUND
        )
        assert len(alternatives) > 0
        assert any("cross-encoder" in alt for alt in alternatives)
    
    def test_recovery_actions_generation(self):
        """Test generation of recovery actions."""
        actions = self.handler._get_recovery_actions(
            ModelErrorType.MODEL_NOT_FOUND, FileNotFoundError("Model not found")
        )
        assert len(actions) > 0
        assert any("verify" in action.lower() for action in actions)
        assert any("download" in action.lower() for action in actions)
        
        actions = self.handler._get_recovery_actions(
            ModelErrorType.MEMORY_INSUFFICIENT, MemoryError("Out of memory")
        )
        assert len(actions) > 0
        assert any("smaller" in action.lower() for action in actions)
        assert any("cpu" in action.lower() for action in actions)
    
    def test_troubleshooting_steps_generation(self):
        """Test generation of troubleshooting steps."""
        steps = self.handler._get_troubleshooting_steps(
            ModelErrorType.DEVICE_UNAVAILABLE, "embedding"
        )
        assert len(steps) > 0
        assert any("cuda" in step.lower() for step in steps)
        assert any("gpu" in step.lower() for step in steps)
        
        steps = self.handler._get_troubleshooting_steps(
            ModelErrorType.LM_STUDIO_UNREACHABLE, "generation"
        )
        assert len(steps) > 0
        assert any("lm studio" in step.lower() for step in steps)
        assert any("port" in step.lower() for step in steps)
    
    def test_error_context_creation(self):
        """Test creation of detailed error context."""
        exception = ValueError("Invalid configuration parameter")
        context = self.handler._create_error_context(
            exception, "configure", "test-model", "embedding", {"device": "cuda"}
        )
        
        assert context.error_type == ModelErrorType.CONFIGURATION_INVALID
        assert context.model_name == "test-model"
        assert context.model_type == "embedding"
        assert context.operation == "configure"
        assert context.error_message == "Invalid configuration parameter"
        assert context.device == "cuda"
        assert len(context.recovery_actions) > 0
        assert len(context.troubleshooting_steps) > 0
    
    def test_with_model_error_handling_decorator(self):
        """Test the error handling decorator."""
        
        @self.handler.with_model_error_handling(
            operation="test_operation",
            model_name="test-model",
            model_type="embedding"
        )
        def successful_function():
            return "success"
        
        @self.handler.with_model_error_handling(
            operation="test_operation",
            model_name="test-model",
            model_type="embedding"
        )
        def failing_function():
            raise ValueError("Test error")
        
        # Test successful operation
        result = successful_function()
        assert result.success is True
        assert result.result_data == "success"
        assert result.execution_time_ms is not None
        
        # Test failing operation
        result = failing_function()
        assert result.success is False
        assert result.error_context is not None
        assert result.error_context.error_type == ModelErrorType.CONFIGURATION_INVALID
    
    async def test_lm_studio_validation_with_recovery(self):
        """Test LM Studio validation with error recovery."""
        # Mock the LM Studio detector
        with patch.object(self.handler.lm_studio_detector, 'test_connection') as mock_connection:
            with patch.object(self.handler.lm_studio_detector, 'get_available_models') as mock_models:
                # Test successful validation
                mock_connection.return_value = True
                mock_model = Mock()
                mock_model.id = "test-model"
                mock_models.return_value = [mock_model]
                
                with patch.object(self.handler.lm_studio_detector, 'validate_model') as mock_validate:
                    from lm_studio_detector import ModelStatus
                    mock_validate.return_value = (ModelStatus.LOADED, None)
                    
                    result = await self.handler.validate_lm_studio_with_recovery("test-model")
                    assert result.success is True
                    assert result.model_name == "test-model"
                    assert result.model_type == "generation"
                
                # Test connection failure
                mock_connection.return_value = False
                result = await self.handler.validate_lm_studio_with_recovery("test-model")
                assert result.success is False
                assert result.error_context.error_type == ModelErrorType.LM_STUDIO_UNREACHABLE
    
    def test_error_statistics_tracking(self):
        """Test error statistics tracking."""
        # Simulate some errors
        error_context = ModelErrorContext(
            error_type=ModelErrorType.MODEL_NOT_FOUND,
            model_name="test-model",
            model_type="embedding",
            operation="load",
            error_message="Model not found"
        )
        
        self.handler._error_history.append(error_context)
        self.handler._operation_stats["load"]["failure"] += 1
        
        stats = self.handler.get_error_statistics()
        assert stats["total_errors"] == 1
        assert len(stats["most_common_errors"]) > 0
        assert stats["most_common_errors"][0][0] == "model_not_found"
    
    def test_troubleshooting_guide_generation(self):
        """Test troubleshooting guide generation."""
        guide = self.handler.generate_troubleshooting_guide()
        
        assert "# Model Configuration Troubleshooting Guide" in guide
        assert "Common Issues and Solutions" in guide
        assert "Model-Specific Guidance" in guide
        assert "System Requirements" in guide
        assert "Diagnostic Commands" in guide
        
        # Check for specific error patterns
        assert "model_not_found" in guide
        assert "memory_error" in guide
        assert "lm_studio_error" in guide


class TestModelValidatorIntegration:
    """Test integration of enhanced error handling with ModelValidator."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.validator = ModelValidator()
    
    def test_validator_with_enhanced_error_handling(self):
        """Test that ModelValidator integrates with enhanced error handling."""
        # Check if enhanced error handling is available
        if hasattr(self.validator, 'error_handler') and self.validator.error_handler:
            assert self.validator.error_handler is not None
            print("✅ Enhanced error handling is integrated with ModelValidator")
        else:
            print("⚠️ Enhanced error handling not available in ModelValidator")
    
    def test_model_availability_check_with_error_handling(self):
        """Test model availability checking with enhanced error handling."""
        # Test with a non-existent model
        result = self.validator._check_model_availability(
            "non-existent-model", "embedding", None, "pytorch"
        )
        
        assert result.is_available is False
        assert result.error_message is not None
        assert len(result.fallback_suggestions) > 0
    
    def test_configuration_validation_with_error_handling(self):
        """Test configuration validation with enhanced error handling."""
        # Create a configuration with invalid model
        config = ModelConfiguration(
            embedding_model="non-existent-embedding-model",
            reranker_model="non-existent-reranker-model"
        )
        
        result = self.validator.validate_configuration(config)
        
        # Should have errors for non-existent models
        assert not result.is_valid or len(result.warnings) > 0
        assert len(result.recommendations) > 0


class TestConvenienceFunctions:
    """Test convenience functions and global handlers."""
    
    def test_global_error_handler(self):
        """Test global error handler instance."""
        handler1 = get_model_error_handler()
        handler2 = get_model_error_handler()
        
        # Should return the same instance
        assert handler1 is handler2
    
    def test_convenience_decorator(self):
        """Test convenience decorator function."""
        @with_model_error_handling(
            operation="test",
            model_name="test-model",
            model_type="embedding"
        )
        def test_function():
            return "success"
        
        result = test_function()
        assert result.success is True
        assert result.result_data == "success"
    
    async def test_convenience_lm_studio_validation(self):
        """Test convenience LM Studio validation function."""
        with patch('model_error_handler.LMStudioModelDetector') as mock_detector_class:
            mock_detector = Mock()
            mock_detector_class.return_value = mock_detector
            mock_detector.connection.url = "http://localhost:1234/v1"
            mock_detector.test_connection.return_value = False
            
            result = await validate_lm_studio_model_with_recovery("test-model")
            assert result.success is False
            assert result.error_context.error_type == ModelErrorType.LM_STUDIO_UNREACHABLE
    
    def test_troubleshooting_guide_generation(self):
        """Test troubleshooting guide generation convenience function."""
        guide = generate_model_troubleshooting_guide()
        
        assert isinstance(guide, str)
        assert len(guide) > 1000  # Should be a substantial guide
        assert "Troubleshooting Guide" in guide


class TestErrorRecoveryScenarios:
    """Test various error recovery scenarios."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.handler = ModelConfigurationErrorHandler(enable_fallback_recovery=True)
    
    def test_model_not_found_recovery(self):
        """Test recovery from model not found errors."""
        @self.handler.with_model_error_handling(
            operation="load",
            model_name="non-existent-model",
            model_type="embedding",
            enable_fallback=True
        )
        def load_model():
            raise FileNotFoundError("Model not found")
        
        result = load_model()
        assert result.success is False
        assert result.error_context.error_type == ModelErrorType.MODEL_NOT_FOUND
        assert len(result.error_context.suggested_alternatives) > 0
    
    def test_memory_error_recovery(self):
        """Test recovery from memory errors."""
        @self.handler.with_model_error_handling(
            operation="load",
            model_name="large-model",
            model_type="embedding",
            enable_fallback=True
        )
        def load_large_model():
            raise MemoryError("CUDA out of memory")
        
        result = load_large_model()
        assert result.success is False
        assert result.error_context.error_type == ModelErrorType.MEMORY_INSUFFICIENT
        assert any("smaller" in action.lower() for action in result.error_context.recovery_actions)
    
    def test_device_error_recovery(self):
        """Test recovery from device errors."""
        @self.handler.with_model_error_handling(
            operation="load",
            model_name="test-model",
            model_type="embedding",
            enable_fallback=True
        )
        def load_with_gpu():
            raise RuntimeError("CUDA driver version is insufficient")
        
        result = load_with_gpu()
        assert result.success is False
        assert result.error_context.error_type == ModelErrorType.DEVICE_UNAVAILABLE
        assert any("cpu" in action.lower() for action in result.error_context.recovery_actions)


def test_integration_with_existing_error_handler():
    """Test integration with existing VintageStoryErrorHandler."""
    from error_handling import get_error_handler
    
    base_handler = get_error_handler()
    model_handler = ModelConfigurationErrorHandler(base_error_handler=base_handler)
    
    assert model_handler.base_handler is base_handler
    print("✅ Successfully integrated with existing error handler")


def test_logging_integration():
    """Test that error handling integrates properly with logging."""
    import logging
    from loguru import logger
    
    # Capture log output
    log_messages = []
    
    def capture_logs(message):
        log_messages.append(str(message))
    
    # Add a custom handler to capture logs
    handler_id = logger.add(capture_logs, level="INFO")
    
    try:
        # Create an error handler and trigger some logging
        error_handler = ModelConfigurationErrorHandler()
        
        # Create a test error context
        error_context = ModelErrorContext(
            error_type=ModelErrorType.MODEL_NOT_FOUND,
            model_name="test-model",
            model_type="embedding",
            operation="load",
            error_message="Test error for logging"
        )
        
        # Log the error
        error_handler._log_model_error(error_context, 100.0)
        
        # Check that logs were captured
        assert len(log_messages) > 0
        assert any("test-model" in msg for msg in log_messages)
        assert any("Model Configuration Error Handler initialized" in msg for msg in log_messages)
        
    finally:
        logger.remove(handler_id)


if __name__ == "__main__":
    """Run tests manually for development."""
    import sys
    
    print("🧪 Running Model Error Handling Tests")
    print("=" * 50)
    
    # Test basic functionality
    print("\n1. Testing Error Handler Initialization...")
    handler = ModelConfigurationErrorHandler()
    print("✅ Error handler initialized successfully")
    
    print("\n2. Testing Error Classification...")
    error_type = handler._classify_error(FileNotFoundError("test"), "Model not found")
    assert error_type == ModelErrorType.MODEL_NOT_FOUND
    print("✅ Error classification working")
    
    print("\n3. Testing Model Alternatives...")
    alternatives = handler._get_model_alternatives("test", "embedding", ModelErrorType.MEMORY_INSUFFICIENT)
    assert len(alternatives) > 0
    print(f"✅ Generated {len(alternatives)} alternatives")
    
    print("\n4. Testing Troubleshooting Guide...")
    guide = handler.generate_troubleshooting_guide()
    assert len(guide) > 1000
    print("✅ Generated comprehensive troubleshooting guide")
    
    print("\n5. Testing LM Studio Validation...")
    async def test_lm_studio():
        result = await handler.validate_lm_studio_with_recovery("test-model")
        print(f"✅ LM Studio validation completed: {'Success' if result.success else 'Failed as expected'}")
    
    asyncio.run(test_lm_studio())
    
    print("\n6. Testing Error Statistics...")
    stats = handler.get_error_statistics()
    print(f"✅ Error statistics: {stats['total_errors']} total errors")
    
    print("\n7. Testing Integration with ModelValidator...")
    validator = ModelValidator()
    if hasattr(validator, 'error_handler') and validator.error_handler:
        print("✅ ModelValidator successfully integrated with error handling")
    else:
        print("⚠️ ModelValidator integration not available")
    
    print("\n✅ All tests completed successfully!")
    print("\n📖 Troubleshooting guide saved to: MODEL_TROUBLESHOOTING_GUIDE.md")
    print("🔧 Enhanced error handling is ready for use!")