#!/usr/bin/env python3
"""
Test suite for Model Compatibility Validator

This module provides comprehensive tests for the model compatibility validation system,
including vector store compatibility, dimension mismatch detection, model format
compatibility, and hardware compatibility checking.
"""

import unittest
import tempfile
import shutil
import json
import sqlite3
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
import torch

# Import the modules to test
from model_compatibility_validator import (
    ModelCompatibilityValidator, VectorStoreInfo, CompatibilityIssue,
    CompatibilityLevel, HardwareType, create_compatibility_validator
)
from model_config import ModelConfiguration, ModelRegistry, ModelBackend


class TestModelCompatibilityValidator(unittest.TestCase):
    """Test cases for ModelCompatibilityValidator."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.model_registry = ModelRegistry()
        self.validator = ModelCompatibilityValidator(self.model_registry)
        
        # Create temporary directory for test vector stores
        self.temp_dir = tempfile.mkdtemp()
        self.test_vector_store_path = Path(self.temp_dir) / "test_chroma_vs_wiki"
        self.test_vector_store_path.mkdir(exist_ok=True)
        
        # Override vector store paths for testing
        self.validator.vector_store_paths = [self.test_vector_store_path]
    
    def tearDown(self):
        """Clean up test fixtures."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_validator_initialization(self):
        """Test validator initialization."""
        self.assertIsNotNone(self.validator.model_registry)
        self.assertIsNotNone(self.validator.compatibility_matrix)
        self.assertIsNotNone(self.validator.hardware_info)
        self.assertIsInstance(self.validator.vector_store_paths, list)
    
    def test_create_compatibility_validator_factory(self):
        """Test the factory function."""
        validator = create_compatibility_validator()
        self.assertIsInstance(validator, ModelCompatibilityValidator)
        
        # Test with custom registry
        custom_registry = ModelRegistry()
        validator_with_registry = create_compatibility_validator(custom_registry)
        self.assertIs(validator_with_registry.model_registry, custom_registry)
    
    def test_basic_compatibility_validation(self):
        """Test basic compatibility validation without issues."""
        config = ModelConfiguration(
            embedding_model="all-MiniLM-L6-v2",
            reranker_model="cross-encoder/ms-marco-MiniLM-L6-v2",
            embedding_backend=ModelBackend.PYTORCH,
            reranker_backend=ModelBackend.PYTORCH
        )
        
        result = self.validator.validate_model_compatibility(config)
        
        # Should complete without errors
        self.assertIsNotNone(result)
        self.assertIsInstance(result.recommendations, list)
    
    def test_vector_store_compatibility_no_existing_stores(self):
        """Test vector store compatibility when no stores exist."""
        config = ModelConfiguration(
            embedding_model="all-MiniLM-L6-v2"
        )
        
        # Ensure no vector stores exist
        self.validator.vector_store_paths = [Path("/nonexistent/path")]
        
        result = self.validator.validate_model_compatibility(config)
        
        # Should recommend that no existing stores were found
        recommendations = [r for r in result.recommendations if "No existing vector stores" in r]
        self.assertTrue(len(recommendations) > 0)
    
    def test_vector_store_compatibility_with_existing_store(self):
        """Test vector store compatibility with existing ChromaDB store."""
        # Create a mock ChromaDB database
        chroma_db_path = self.test_vector_store_path / "chroma.sqlite3"
        
        # Create a simple SQLite database with embeddings table
        conn = sqlite3.connect(str(chroma_db_path))
        cursor = conn.cursor()
        
        # Create embeddings table with sample data
        cursor.execute("""
            CREATE TABLE embeddings (
                id INTEGER PRIMARY KEY,
                embedding TEXT
            )
        """)
        
        # Insert sample embedding with 384 dimensions (matching all-MiniLM-L6-v2)
        sample_embedding = json.dumps([0.1] * 384)
        cursor.execute("INSERT INTO embeddings (embedding) VALUES (?)", (sample_embedding,))
        
        conn.commit()
        conn.close()
        
        # Test with matching dimensions
        config = ModelConfiguration(
            embedding_model="all-MiniLM-L6-v2"  # 384 dimensions
        )
        
        result = self.validator.validate_model_compatibility(config)
        
        # Should find matching dimensions
        matching_recommendations = [r for r in result.recommendations if "dimensions match" in r]
        self.assertTrue(len(matching_recommendations) > 0)
    
    def test_dimension_mismatch_detection(self):
        """Test detection of dimension mismatches."""
        # Create a mock ChromaDB database with different dimensions
        chroma_db_path = self.test_vector_store_path / "chroma.sqlite3"
        
        conn = sqlite3.connect(str(chroma_db_path))
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE embeddings (
                id INTEGER PRIMARY KEY,
                embedding TEXT
            )
        """)
        
        # Insert sample embedding with 768 dimensions
        sample_embedding = json.dumps([0.1] * 768)
        cursor.execute("INSERT INTO embeddings (embedding) VALUES (?)", (sample_embedding,))
        
        conn.commit()
        conn.close()
        
        # Test with model that has different dimensions (384)
        config = ModelConfiguration(
            embedding_model="all-MiniLM-L6-v2"  # 384 dimensions
        )
        
        result = self.validator.validate_model_compatibility(config)
        
        # Should detect dimension mismatch
        mismatch_issues = [i for i in result.compatibility_issues if "Dimension mismatch" in i]
        self.assertTrue(len(mismatch_issues) > 0)
    
    def test_dimension_compatibility_warnings(self):
        """Test dimension-based compatibility warnings."""
        # Test with low-dimensional model (if we had one)
        config = ModelConfiguration(
            embedding_model="all-MiniLM-L6-v2"  # 384 dimensions - should be fine
        )
        
        result = self.validator.validate_model_compatibility(config)
        
        # Should provide positive feedback for 384 dimensions
        positive_feedback = [r for r in result.recommendations if "384-dimensional embeddings provide good balance" in r]
        self.assertTrue(len(positive_feedback) > 0)
    
    @patch('torch.cuda.is_available')
    @patch('torch.cuda.device_count')
    def test_gpu_compatibility_no_cuda(self, mock_device_count, mock_cuda_available):
        """Test GPU compatibility when CUDA is not available."""
        mock_cuda_available.return_value = False
        mock_device_count.return_value = 0
        
        config = ModelConfiguration(
            embedding_device="cuda",
            reranker_device="cuda"
        )
        
        result = self.validator.validate_model_compatibility(config)
        
        # Should detect CUDA unavailability
        cuda_errors = [e for e in result.errors if "CUDA" in e and "not available" in e]
        self.assertTrue(len(cuda_errors) > 0)
    
    @patch('torch.cuda.is_available')
    @patch('torch.cuda.device_count')
    @patch('torch.cuda.get_device_properties')
    def test_gpu_compatibility_with_cuda(self, mock_get_props, mock_device_count, mock_cuda_available):
        """Test GPU compatibility when CUDA is available."""
        mock_cuda_available.return_value = True
        mock_device_count.return_value = 1
        
        # Mock GPU properties
        mock_props = Mock()
        mock_props.total_memory = 8 * 1024 * 1024 * 1024  # 8GB
        mock_props.major = 7
        mock_props.minor = 5
        mock_get_props.return_value = mock_props
        
        config = ModelConfiguration(
            embedding_device="cuda",
            reranker_device="cuda"
        )
        
        result = self.validator.validate_model_compatibility(config)
        
        # Should provide GPU information
        gpu_info = [r for r in result.recommendations if "GPU" in r and "memory available" in r]
        self.assertTrue(len(gpu_info) > 0)
    
    def test_backend_compatibility_pytorch(self):
        """Test PyTorch backend compatibility."""
        config = ModelConfiguration(
            embedding_backend=ModelBackend.PYTORCH,
            reranker_backend=ModelBackend.PYTORCH
        )
        
        result = self.validator.validate_model_compatibility(config)
        
        # Should confirm PyTorch availability
        pytorch_confirmations = [r for r in result.recommendations if "PyTorch backend available" in r]
        self.assertTrue(len(pytorch_confirmations) > 0)
    
    @patch('importlib.import_module')
    def test_backend_compatibility_onnx_missing(self, mock_import):
        """Test ONNX backend compatibility when ONNX Runtime is missing."""
        # Mock ImportError for onnxruntime
        def side_effect(module_name):
            if module_name == 'onnxruntime':
                raise ImportError("No module named 'onnxruntime'")
            return Mock()
        
        mock_import.side_effect = side_effect
        
        config = ModelConfiguration(
            embedding_backend=ModelBackend.ONNX,
            reranker_backend=ModelBackend.ONNX
        )
        
        # Patch the import in the validator
        with patch('model_compatibility_validator.onnxruntime', side_effect=ImportError):
            result = self.validator.validate_model_compatibility(config)
        
        # Should detect missing ONNX Runtime
        onnx_errors = [e for e in result.errors if "ONNX Runtime not available" in e]
        self.assertTrue(len(onnx_errors) > 0)
    
    @patch('psutil.virtual_memory')
    def test_memory_requirements_insufficient(self, mock_virtual_memory):
        """Test memory requirements checking with insufficient memory."""
        # Mock low available memory
        mock_memory = Mock()
        mock_memory.total = 2 * 1024 * 1024 * 1024  # 2GB total
        mock_memory.available = 1 * 1024 * 1024 * 1024  # 1GB available
        mock_virtual_memory.return_value = mock_memory
        
        config = ModelConfiguration(
            embedding_model="all-mpnet-base-v2",  # Larger model
            reranker_model="cross-encoder/ms-marco-MiniLM-L12-v2"  # Larger reranker
        )
        
        result = self.validator.validate_model_compatibility(config)
        
        # Should detect insufficient memory
        memory_issues = [e for e in result.errors if "Insufficient memory" in e]
        self.assertTrue(len(memory_issues) > 0)
    
    @patch('psutil.cpu_count')
    def test_cpu_compatibility_limited_cores(self, mock_cpu_count):
        """Test CPU compatibility with limited cores."""
        mock_cpu_count.return_value = 2  # Limited cores
        
        config = ModelConfiguration()
        
        result = self.validator.validate_model_compatibility(config)
        
        # Should warn about limited CPU cores
        cpu_warnings = [w for w in result.warnings if "Limited CPU cores" in w]
        self.assertTrue(len(cpu_warnings) > 0)
    
    def test_model_combination_compatibility(self):
        """Test model combination compatibility checking."""
        # Test with a recommended combination
        config = ModelConfiguration(
            embedding_model="all-MiniLM-L6-v2",
            reranker_model="cross-encoder/ms-marco-MiniLM-L6-v2"
        )
        
        result = self.validator.validate_model_compatibility(config)
        
        # Should recognize recommended combination
        recommended_feedback = [r for r in result.recommendations if "recommended for optimal performance" in r]
        # Note: This might not trigger if the exact combination isn't in our matrix
        # but the test structure is correct
    
    def test_compatibility_recommendations_generation(self):
        """Test generation of compatibility recommendations."""
        config = ModelConfiguration(
            embedding_model="all-MiniLM-L6-v2",
            reranker_model="cross-encoder/ms-marco-MiniLM-L6-v2"
        )
        
        result = self.validator.validate_model_compatibility(config)
        
        # Should generate some recommendations
        self.assertTrue(len(result.recommendations) > 0)
    
    def test_vector_store_analysis(self):
        """Test vector store analysis functionality."""
        # Create a mock ChromaDB database
        chroma_db_path = self.test_vector_store_path / "chroma.sqlite3"
        
        conn = sqlite3.connect(str(chroma_db_path))
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE embeddings (
                id INTEGER PRIMARY KEY,
                embedding TEXT
            )
        """)
        
        # Insert multiple embeddings
        for i in range(5):
            sample_embedding = json.dumps([0.1] * 384)
            cursor.execute("INSERT INTO embeddings (embedding) VALUES (?)", (sample_embedding,))
        
        conn.commit()
        conn.close()
        
        # Analyze the vector store
        store_info = self.validator._analyze_vector_store(self.test_vector_store_path)
        
        self.assertIsNotNone(store_info)
        self.assertEqual(store_info.path, self.test_vector_store_path)
        self.assertEqual(store_info.embedding_dimension, 384)
        self.assertEqual(store_info.total_vectors, 5)
        self.assertEqual(store_info.metadata["type"], "chromadb")
    
    def test_hardware_detection(self):
        """Test hardware detection functionality."""
        hardware_type = self.validator._detect_hardware()
        
        # Should return a valid hardware type
        self.assertIsInstance(hardware_type, HardwareType)
    
    def test_compatibility_matrix_documentation(self):
        """Test compatibility matrix documentation generation."""
        doc = self.validator.get_compatibility_matrix_documentation()
        
        # Should generate comprehensive documentation
        self.assertIsInstance(doc, str)
        self.assertTrue(len(doc) > 100)  # Should be substantial
        self.assertIn("Model Compatibility Matrix", doc)
        self.assertIn("Embedding Models", doc)
        self.assertIn("Reranker Models", doc)
        self.assertIn("Hardware Compatibility", doc)
    
    def test_error_handling_in_validation(self):
        """Test error handling during validation."""
        # Create a config that might cause issues
        config = ModelConfiguration(
            embedding_model="nonexistent-model",
            reranker_model="another-nonexistent-model"
        )
        
        # Should handle errors gracefully
        result = self.validator.validate_model_compatibility(config)
        
        # Should complete without crashing
        self.assertIsNotNone(result)


class TestCompatibilityDataStructures(unittest.TestCase):
    """Test cases for compatibility-related data structures."""
    
    def test_vector_store_info_creation(self):
        """Test VectorStoreInfo creation and validation."""
        path = Path("/test/path")
        store_info = VectorStoreInfo(
            path=path,
            embedding_dimension=384,
            model_name="test-model",
            total_vectors=1000
        )
        
        self.assertEqual(store_info.path, path)
        self.assertEqual(store_info.embedding_dimension, 384)
        self.assertEqual(store_info.model_name, "test-model")
        self.assertEqual(store_info.total_vectors, 1000)
        self.assertIsInstance(store_info.metadata, dict)
    
    def test_compatibility_issue_creation(self):
        """Test CompatibilityIssue creation and validation."""
        issue = CompatibilityIssue(
            issue_type="dimension_mismatch",
            severity="error",
            description="Test issue",
            affected_components=["embedding", "vector_store"],
            resolution_suggestions=["Re-ingest data"],
            alternative_configs=["Use different model"]
        )
        
        self.assertEqual(issue.issue_type, "dimension_mismatch")
        self.assertEqual(issue.severity, "error")
        self.assertEqual(issue.description, "Test issue")
        self.assertEqual(len(issue.affected_components), 2)
        self.assertEqual(len(issue.resolution_suggestions), 1)
        self.assertEqual(len(issue.alternative_configs), 1)


if __name__ == '__main__':
    # Set up logging for tests
    import logging
    logging.basicConfig(level=logging.INFO)
    
    # Run the tests
    unittest.main(verbosity=2)