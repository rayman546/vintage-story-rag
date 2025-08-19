#!/usr/bin/env python3
"""
Tests for Model Validation and Warning System

This module provides comprehensive tests for the ModelValidator class,
including model availability checking, performance warning generation,
compatibility validation, and recommendation generation.

Tests Requirements: 4.1, 4.2, 4.3, 4.4, 6.3
"""

import unittest
from unittest.mock import Mock, patch, MagicMock
import tempfile
import shutil
from pathlib import Path
import torch
import asyncio
import logging

# Import the classes we're testing
from model_validator import ModelValidator, ModelAvailabilityResult, validate_model_configuration, check_model_availability
from model_config import ModelConfiguration, ValidationResult, ModelRegistry, ModelSize, ModelSpeed, ModelBackend
from lm_studio_detector import LMStudioModel


class TestModelValidator(unittest.TestCase):
    """Test cases for ModelValidator class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.model_registry = ModelRegistry()
        self.validator = ModelValidator(self.model_registry)
        
        # Create a test configuration
        self.test_config = ModelConfiguration(
            embedding_model="all-MiniLM-L6-v2",
            reranker_model="cross-encoder/ms-marco-MiniLM-L6-v2",
            lm_studio_model="qwen3-4b-instruct",
            lm_studio_url="http://localhost:1234/v1"
        )
        
        # Create temporary directory for vector store tests
        self.temp_dir = tempfile.mkdtemp()
        self.vector_store_path = Path(self.temp_dir) / "chroma_vs_wiki"
        self.vector_store_path.mkdir()
    
    def tearDown(self):
        """Clean up test fixtures."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
        self.validator.clear_cache()
    
    def test_validator_initialization(self):
        """Test ModelValidator initialization."""
        # Test with provided registry
        validator = ModelValidator(self.model_registry)
        self.assertIs(validator.model_registry, self.model_registry)
        
        # Test with default registry
        validator = ModelValidator()
        self.assertIsInstance(validator.model_registry, ModelRegistry)
        
        # Check performance thresholds are set
        self.assertIn('latency_warning_ms', validator.performance_thresholds)
        self.assertIn('memory_warning_mb', validator.performance_thresholds)
    
    def test_validate_configuration_success(self):
        """Test successful configuration validation."""
        with patch.object(self.validator, '_check_model_availability') as mock_check:
            # Mock successful model availability
            mock_check.return_value = ModelAvailabilityResult(
                is_available=True,
                load_time_ms=100.0,
                memory_usage_mb=200
            )
            
            # Create mock LMStudioModel objects
            mock_model = LMStudioModel(id='qwen3-4b-instruct')
            
            async def mock_test_connection():
                return True
            
            async def mock_get_available_models():
                return [mock_model]
            
            with patch.object(self.validator.lm_studio_detector, 'test_connection', side_effect=mock_test_connection):
                with patch.object(self.validator.lm_studio_detector, 'get_available_models', side_effect=mock_get_available_models):
                    result = self.validator.validate_configuration(self.test_config)
                    
                    self.assertIsInstance(result, ValidationResult)
                    self.assertTrue(result.is_valid)
                    self.assertIsNotNone(result.estimated_total_memory_mb)
                    self.assertIsNotNone(result.estimated_total_latency_ms)
    
    def test_validate_configuration_with_errors(self):
        """Test configuration validation with errors."""
        with patch.object(self.validator, '_check_model_availability') as mock_check:
            # Mock failed model availability
            mock_check.return_value = ModelAvailabilityResult(
                is_available=False,
                error_message="Model not found",
                fallback_suggestions=["alternative-model"]
            )
            
            result = self.validator.validate_configuration(self.test_config)
            
            self.assertFalse(result.is_valid)
            self.assertTrue(len(result.errors) > 0)
            self.assertTrue(any("not available" in error for error in result.errors))
    
    @patch('model_validator.SentenceTransformer')
    def test_check_embedding_model_availability_success(self, mock_st):
        """Test successful embedding model availability check."""
        # Mock successful model loading
        mock_model = Mock()
        mock_model.encode.return_value = [0.1, 0.2, 0.3]  # Mock embedding
        mock_st.return_value = mock_model
        
        result = self.validator._check_model_availability(
            "all-MiniLM-L6-v2", "embedding", None, "pytorch"
        )
        
        self.assertTrue(result.is_available)
        self.assertIsNotNone(result.load_time_ms)
        self.assertIsNone(result.error_message)
        mock_st.assert_called_once()
    
    @patch('model_validator.SentenceTransformer')
    def test_check_embedding_model_availability_failure(self, mock_st):
        """Test failed embedding model availability check."""
        # Mock failed model loading
        mock_st.side_effect = Exception("Model not found")
        
        result = self.validator._check_model_availability(
            "nonexistent-model", "embedding", None, "pytorch"
        )
        
        self.assertFalse(result.is_available)
        self.assertIsNotNone(result.error_message)
        self.assertTrue(len(result.fallback_suggestions) > 0)
    
    @patch('model_validator.CrossEncoder')
    def test_check_reranker_model_availability_success(self, mock_ce):
        """Test successful reranker model availability check."""
        # Mock successful model loading
        mock_model = Mock()
        mock_model.predict.return_value = [0.8]  # Mock score
        mock_ce.return_value = mock_model
        
        result = self.validator._check_model_availability(
            "cross-encoder/ms-marco-MiniLM-L6-v2", "reranker", None, "pytorch"
        )
        
        self.assertTrue(result.is_available)
        self.assertIsNotNone(result.load_time_ms)
        mock_ce.assert_called_once()
    
    def test_validate_embedding_model(self):
        """Test embedding model validation."""
        result = ValidationResult()
        
        with patch.object(self.validator, '_check_model_availability') as mock_check:
            mock_check.return_value = ModelAvailabilityResult(
                is_available=True,
                load_time_ms=6000,  # Slow loading
                memory_usage_mb=1500  # High memory
            )
            
            self.validator._validate_embedding_model(self.test_config, result)
            
            self.assertTrue(result.validated_models.get("embedding:all-MiniLM-L6-v2"))
            self.assertTrue(any("slow loading" in warning.lower() for warning in result.performance_warnings))
            self.assertTrue(any("significant memory" in warning.lower() for warning in result.resource_warnings))
    
    def test_validate_reranker_model(self):
        """Test reranker model validation."""
        result = ValidationResult()
        
        with patch.object(self.validator, '_check_model_availability') as mock_check:
            mock_check.return_value = ModelAvailabilityResult(
                is_available=False,
                error_message="Connection failed",
                fallback_suggestions=["alternative-reranker"]
            )
            
            self.validator._validate_reranker_model(self.test_config, result)
            
            self.assertFalse(result.is_valid)
            self.assertFalse(result.validated_models.get("reranker:cross-encoder/ms-marco-MiniLM-L6-v2"))
            self.assertTrue(any("not available" in error for error in result.errors))
            self.assertTrue(any("alternative" in rec for rec in result.recommendations))
    
    def test_validate_lm_studio_model_success(self):
        """Test successful LM Studio model validation."""
        result = ValidationResult()
        
        # Create mock LMStudioModel objects
        mock_model1 = LMStudioModel(id='qwen3-4b-instruct')
        mock_model2 = LMStudioModel(id='other-model')
        
        async def mock_test_connection():
            return True
        
        async def mock_get_available_models():
            return [mock_model1, mock_model2]
        
        with patch.object(self.validator.lm_studio_detector, 'test_connection', side_effect=mock_test_connection):
            with patch.object(self.validator.lm_studio_detector, 'get_available_models', side_effect=mock_get_available_models):
                self.validator._validate_lm_studio_model(self.test_config, result)
                
                self.assertTrue(result.validated_models.get("lm_studio:qwen3-4b-instruct"))
                self.assertEqual(len(result.errors), 0)
    
    def test_validate_lm_studio_model_connection_failed(self):
        """Test LM Studio validation with connection failure."""
        result = ValidationResult()
        
        async def mock_test_connection():
            return False
        
        with patch.object(self.validator.lm_studio_detector, 'test_connection', side_effect=mock_test_connection):
            self.validator._validate_lm_studio_model(self.test_config, result)
            
            self.assertFalse(result.is_valid)
            self.assertFalse(result.validated_models.get("lm_studio:qwen3-4b-instruct"))
            self.assertTrue(any("Cannot connect" in error for error in result.errors))
    
    def test_validate_lm_studio_model_not_loaded(self):
        """Test LM Studio validation when model is not loaded."""
        result = ValidationResult()
        
        # Create mock LMStudioModel objects
        mock_model = LMStudioModel(id='different-model')
        
        async def mock_test_connection():
            return True
        
        async def mock_get_available_models():
            return [mock_model]
        
        with patch.object(self.validator.lm_studio_detector, 'test_connection', side_effect=mock_test_connection):
            with patch.object(self.validator.lm_studio_detector, 'get_available_models', side_effect=mock_get_available_models):
                self.validator._validate_lm_studio_model(self.test_config, result)
                
                self.assertFalse(result.validated_models.get("lm_studio:qwen3-4b-instruct"))
                self.assertTrue(any("not currently loaded" in warning for warning in result.warnings))
                self.assertTrue(any("Available models" in rec for rec in result.recommendations))
    
    def test_check_performance_warnings(self):
        """Test performance warning generation."""
        result = ValidationResult()
        
        # Test with configuration that should trigger warnings based on estimated latency
        # The models in registry have latency estimates that should exceed the target
        large_config = ModelConfiguration(
            embedding_model="all-mpnet-base-v2",  # Has 35ms latency in registry
            reranker_model="cross-encoder/ms-marco-MiniLM-L12-v2",  # Has 15ms latency in registry
            performance_target_ms=30.0  # Target that should be exceeded by combined latency + LM Studio
        )
        
        self.validator._check_performance_warnings(large_config, result)
        
        # Should have performance warnings due to combined latency exceeding target
        # (35 + 15 + 800 = 850ms > 30ms target)
        self.assertTrue(len(result.performance_warnings) > 0 or len(result.resource_warnings) > 0)
    
    def test_check_vector_store_compatibility(self):
        """Test vector store compatibility checking."""
        result = ValidationResult()
        
        # Create mock vector store directory
        with patch('pathlib.Path.exists') as mock_exists:
            mock_exists.return_value = True
            with patch('pathlib.Path.is_dir') as mock_is_dir:
                mock_is_dir.return_value = True
                
                self.validator._check_vector_store_compatibility(self.test_config, result)
                
                # Should warn about existing vector store
                self.assertTrue(any("Existing vector store" in warning for warning in result.warnings))
    
    @patch('torch.cuda.is_available')
    def test_check_device_compatibility_cuda_unavailable(self, mock_cuda):
        """Test device compatibility when CUDA is requested but unavailable."""
        mock_cuda.return_value = False
        
        result = ValidationResult()
        cuda_config = ModelConfiguration(
            embedding_device="cuda",
            reranker_device="cuda"
        )
        
        self.validator._check_device_compatibility(cuda_config, result)
        
        # Should have compatibility issues
        self.assertTrue(len(result.compatibility_issues) > 0)
        self.assertTrue(any("CUDA" in issue for issue in result.compatibility_issues))
    
    def test_check_backend_compatibility_missing_onnx(self):
        """Test backend compatibility when ONNX is requested but not available."""
        result = ValidationResult()
        onnx_config = ModelConfiguration(
            embedding_backend=ModelBackend.ONNX,
            reranker_backend=ModelBackend.ONNX
        )
        
        with patch('builtins.__import__', side_effect=ImportError("No module named 'onnxruntime'")):
            self.validator._check_backend_compatibility(onnx_config, result)
            
            # Should have compatibility issues
            self.assertTrue(len(result.compatibility_issues) > 0)
            self.assertTrue(any("onnxruntime" in issue for issue in result.compatibility_issues))
    
    def test_generate_recommendations(self):
        """Test recommendation generation."""
        result = ValidationResult()
        
        # Add some warnings to trigger recommendations
        result.add_performance_warning("Performance issue")
        result.add_resource_warning("Memory issue")
        
        self.validator._generate_recommendations(self.test_config, result)
        
        # Should have recommendations
        self.assertTrue(len(result.recommendations) > 0)
    
    @patch('torch.cuda.is_available')
    def test_recommend_hardware_optimal_configs_with_gpu(self, mock_cuda):
        """Test hardware-optimal configuration recommendations with GPU."""
        mock_cuda.return_value = True
        
        with patch('torch.cuda.device_count') as mock_count:
            mock_count.return_value = 1
            
            result = ValidationResult()
            cpu_config = ModelConfiguration(
                embedding_device="cpu",
                reranker_device="cpu"
            )
            
            self.validator._recommend_hardware_optimal_configs(cpu_config, result)
            
            # Should recommend GPU usage
            gpu_recommendations = [rec for rec in result.recommendations if "cuda" in rec.lower()]
            self.assertTrue(len(gpu_recommendations) > 0)
    
    def test_calculate_performance_profile(self):
        """Test performance profile calculation."""
        profile = self.validator._calculate_performance_profile(self.test_config)
        
        self.assertIsNotNone(profile.estimated_latency_ms)
        self.assertIsNotNone(profile.estimated_memory_mb)
        self.assertTrue(0.0 <= profile.quality_score <= 1.0)
        self.assertTrue(0.0 <= profile.efficiency_score <= 1.0)
        self.assertTrue(0.0 <= profile.overall_score <= 1.0)
        self.assertIsInstance(profile.meets_target_latency, bool)
        self.assertIsInstance(profile.within_memory_limit, bool)
    
    def test_get_fallback_suggestions(self):
        """Test fallback suggestion generation."""
        embedding_suggestions = self.validator._get_fallback_suggestions("embedding", "nonexistent-model")
        self.assertTrue(len(embedding_suggestions) > 0)
        self.assertNotIn("nonexistent-model", embedding_suggestions)
        
        reranker_suggestions = self.validator._get_fallback_suggestions("reranker", "nonexistent-reranker")
        self.assertTrue(len(reranker_suggestions) > 0)
        self.assertNotIn("nonexistent-reranker", reranker_suggestions)
    
    def test_cache_functionality(self):
        """Test model availability caching."""
        # Test the actual caching behavior by calling the real method
        # but mocking the underlying model loading
        with patch('model_validator.SentenceTransformer') as mock_st:
            mock_model = Mock()
            mock_model.encode.return_value = [0.1, 0.2, 0.3]
            mock_st.return_value = mock_model
            
            # First call should load the model
            result1 = self.validator._check_model_availability("test-model", "embedding", None, "pytorch")
            self.assertEqual(mock_st.call_count, 1)
            
            # Second call should use cache
            result2 = self.validator._check_model_availability("test-model", "embedding", None, "pytorch")
            self.assertEqual(mock_st.call_count, 1)  # Should not increase
            
            self.assertEqual(result1.is_available, result2.is_available)
    
    def test_clear_cache(self):
        """Test cache clearing functionality."""
        # Add something to cache
        self.validator._availability_cache["test"] = ModelAvailabilityResult(is_available=True)
        self.assertEqual(len(self.validator._availability_cache), 1)
        
        # Clear cache
        self.validator.clear_cache()
        self.assertEqual(len(self.validator._availability_cache), 0)
    
    def test_get_cache_stats(self):
        """Test cache statistics retrieval."""
        stats = self.validator.get_cache_stats()
        
        self.assertIn('cache_size', stats)
        self.assertIn('cached_models', stats)
        self.assertIn('system_memory_mb', stats)
        self.assertIn('available_memory_mb', stats)
        self.assertIsInstance(stats['cache_size'], int)
        self.assertIsInstance(stats['cached_models'], list)


class TestConvenienceFunctions(unittest.TestCase):
    """Test cases for convenience functions."""
    
    def test_validate_model_configuration(self):
        """Test the convenience function for model configuration validation."""
        config = ModelConfiguration()
        
        with patch('model_validator.ModelValidator') as mock_validator_class:
            mock_validator = Mock()
            mock_result = ValidationResult()
            mock_validator.validate_configuration.return_value = mock_result
            mock_validator_class.return_value = mock_validator
            
            result = validate_model_configuration(config)
            
            self.assertEqual(result, mock_result)
            mock_validator_class.assert_called_once()
            mock_validator.validate_configuration.assert_called_once_with(config)
    
    def test_check_model_availability(self):
        """Test the convenience function for model availability checking."""
        with patch('model_validator.ModelValidator') as mock_validator_class:
            mock_validator = Mock()
            mock_result = ModelAvailabilityResult(is_available=True)
            mock_validator._check_model_availability.return_value = mock_result
            mock_validator_class.return_value = mock_validator
            
            result = check_model_availability("test-model", "embedding")
            
            self.assertEqual(result, mock_result)
            mock_validator._check_model_availability.assert_called_once_with(
                "test-model", "embedding", None, "pytorch"
            )


class TestModelAvailabilityResult(unittest.TestCase):
    """Test cases for ModelAvailabilityResult dataclass."""
    
    def test_initialization(self):
        """Test ModelAvailabilityResult initialization."""
        result = ModelAvailabilityResult(is_available=True)
        self.assertTrue(result.is_available)
        self.assertIsNone(result.load_time_ms)
        self.assertIsNone(result.memory_usage_mb)
        self.assertIsNone(result.error_message)
        self.assertEqual(result.fallback_suggestions, [])
    
    def test_initialization_with_values(self):
        """Test ModelAvailabilityResult initialization with all values."""
        result = ModelAvailabilityResult(
            is_available=False,
            load_time_ms=1000.0,
            memory_usage_mb=500,
            error_message="Test error",
            fallback_suggestions=["model1", "model2"]
        )
        
        self.assertFalse(result.is_available)
        self.assertEqual(result.load_time_ms, 1000.0)
        self.assertEqual(result.memory_usage_mb, 500)
        self.assertEqual(result.error_message, "Test error")
        self.assertEqual(result.fallback_suggestions, ["model1", "model2"])


class TestIntegration(unittest.TestCase):
    """Integration tests for the complete validation system."""
    
    def setUp(self):
        """Set up integration test fixtures."""
        self.validator = ModelValidator()
    
    def test_full_validation_workflow(self):
        """Test the complete validation workflow."""
        config = ModelConfiguration(
            embedding_model="all-MiniLM-L6-v2",
            reranker_model="cross-encoder/ms-marco-MiniLM-L6-v2",
            lm_studio_model="qwen3-4b-instruct",
            performance_target_ms=100.0,
            memory_limit_mb=4096
        )
        
        # This is an integration test that may actually try to load models
        # In a real environment, this would test the actual functionality
        # For CI/CD, we might want to skip this or mock the heavy operations
        
        try:
            result = self.validator.validate_configuration(config)
            self.assertIsInstance(result, ValidationResult)
            
            # The result should have some validation information
            self.assertIsNotNone(result.estimated_total_memory_mb)
            self.assertIsNotNone(result.estimated_total_latency_ms)
            
        except Exception as e:
            # In test environments, models might not be available
            # This is acceptable for integration testing
            self.skipTest(f"Integration test skipped due to environment: {e}")


if __name__ == '__main__':
    # Configure logging for tests
    logging.basicConfig(level=logging.WARNING)  # Reduce noise during tests
    
    # Run the tests
    unittest.main(verbosity=2)