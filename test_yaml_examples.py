#!/usr/bin/env python3
"""
Test script for YAML configuration examples.

This script validates all the example YAML configuration files to ensure
they load correctly and contain expected values.
"""

import os
from pathlib import Path
from model_config import ConfigurationLoader


def test_speed_optimized_config():
    """Test speed-optimized configuration example."""
    print("🧪 Testing speed-optimized configuration...")
    
    loader = ConfigurationLoader()
    config = loader.load_configuration(config_file_path="config_examples/speed_optimized.yaml")
    
    # Verify speed-optimized settings
    assert config.embedding_model == "all-MiniLM-L6-v2"
    assert config.embedding_device == "cuda"
    assert config.embedding_backend.value == "onnx"
    assert config.reranker_model == "cross-encoder/ms-marco-MiniLM-L6-v2"
    assert config.reranker_device == "cuda"
    assert config.reranker_backend.value == "onnx"
    assert config.llm_temperature == 0.3
    assert config.llm_max_tokens == 300
    assert config.retrieval_k == 8
    assert config.rerank_k == 3
    assert config.performance_target_ms == 50.0
    assert config.memory_limit_mb == 2048
    
    print("✅ Speed-optimized configuration test passed")


def test_quality_optimized_config():
    """Test quality-optimized configuration example."""
    print("🧪 Testing quality-optimized configuration...")
    
    loader = ConfigurationLoader()
    config = loader.load_configuration(config_file_path="config_examples/quality_optimized.yaml")
    
    # Verify quality-optimized settings
    assert config.embedding_model == "all-mpnet-base-v2"
    assert config.embedding_device == "cuda"
    assert config.embedding_backend.value == "pytorch"
    assert config.reranker_model == "cross-encoder/ms-marco-MiniLM-L12-v2"
    assert config.reranker_device == "cuda"
    assert config.reranker_backend.value == "pytorch"
    assert config.llm_temperature == 0.7
    assert config.llm_max_tokens == 800
    assert config.retrieval_k == 15
    assert config.rerank_k == 8
    assert config.performance_target_ms == 200.0
    assert config.memory_limit_mb == 8192
    
    print("✅ Quality-optimized configuration test passed")


def test_cpu_only_config():
    """Test CPU-only configuration example."""
    print("🧪 Testing CPU-only configuration...")
    
    loader = ConfigurationLoader()
    config = loader.load_configuration(config_file_path="config_examples/cpu_only.yaml")
    
    # Verify CPU-only settings
    assert config.embedding_model == "all-MiniLM-L6-v2"
    assert config.embedding_device == "cpu"
    assert config.embedding_backend.value == "pytorch"
    assert config.reranker_model == "cross-encoder/ms-marco-MiniLM-L6-v2"
    assert config.reranker_device == "cpu"
    assert config.reranker_backend.value == "pytorch"
    assert config.performance_target_ms == 300.0
    assert config.memory_limit_mb == 4096
    
    print("✅ CPU-only configuration test passed")


def test_development_config():
    """Test development configuration example."""
    print("🧪 Testing development configuration...")
    
    loader = ConfigurationLoader()
    config = loader.load_configuration(config_file_path="config_examples/development.yaml")
    
    # Verify development settings
    assert config.embedding_model == "all-MiniLM-L6-v2"
    assert config.embedding_device == "auto"
    assert config.embedding_backend.value == "pytorch"
    assert config.reranker_model == "cross-encoder/ms-marco-MiniLM-L6-v2"
    assert config.reranker_device == "auto"
    assert config.reranker_backend.value == "pytorch"
    assert config.llm_temperature == 0.1
    assert config.llm_max_tokens == 200
    assert config.retrieval_k == 5
    assert config.rerank_k == 3
    assert config.enable_performance_warnings == True
    assert config.performance_target_ms == 100.0
    assert config.memory_limit_mb == 2048
    
    print("✅ Development configuration test passed")


def test_production_config():
    """Test production configuration example."""
    print("🧪 Testing production configuration...")
    
    loader = ConfigurationLoader()
    config = loader.load_configuration(config_file_path="config_examples/production.yaml")
    
    # Verify production settings
    assert config.embedding_model == "all-MiniLM-L6-v2"
    assert config.embedding_device == "cuda"
    assert config.embedding_backend.value == "onnx"
    assert config.reranker_model == "cross-encoder/ms-marco-MiniLM-L6-v2"
    assert config.reranker_device == "cuda"
    assert config.reranker_backend.value == "onnx"
    assert config.llm_temperature == 0.7
    assert config.llm_max_tokens == 500
    assert config.retrieval_k == 10
    assert config.rerank_k == 5
    assert config.enable_performance_warnings == False
    assert config.performance_target_ms == 100.0
    assert config.memory_limit_mb == 6144
    
    print("✅ Production configuration test passed")


def test_all_examples_exist():
    """Test that all example files exist and are readable."""
    print("🧪 Testing that all example files exist...")
    
    expected_files = [
        "config_examples/speed_optimized.yaml",
        "config_examples/quality_optimized.yaml", 
        "config_examples/cpu_only.yaml",
        "config_examples/development.yaml",
        "config_examples/production.yaml",
        "config_examples/README.md"
    ]
    
    for file_path in expected_files:
        path = Path(file_path)
        assert path.exists(), f"Example file missing: {file_path}"
        assert path.is_file(), f"Path is not a file: {file_path}"
        
        # For YAML files, ensure they're valid
        if file_path.endswith('.yaml'):
            loader = ConfigurationLoader()
            config = loader.load_configuration(config_file_path=file_path)
            assert config is not None, f"Failed to load configuration from {file_path}"
    
    print("✅ All example files exist and are valid")


def test_documentation_exists():
    """Test that documentation files exist."""
    print("🧪 Testing that documentation files exist...")
    
    expected_docs = [
        "YAML_CONFIGURATION_GUIDE.md",
        "config_examples/README.md"
    ]
    
    for doc_path in expected_docs:
        path = Path(doc_path)
        assert path.exists(), f"Documentation file missing: {doc_path}"
        assert path.is_file(), f"Path is not a file: {doc_path}"
        
        # Ensure documentation is not empty
        content = path.read_text(encoding='utf-8')
        assert len(content.strip()) > 100, f"Documentation file too short: {doc_path}"
    
    print("✅ All documentation files exist and have content")


def main():
    """Run all YAML configuration example tests."""
    print("🚀 Running YAML Configuration Example tests...\n")
    
    try:
        test_all_examples_exist()
        test_documentation_exists()
        test_speed_optimized_config()
        test_quality_optimized_config()
        test_cpu_only_config()
        test_development_config()
        test_production_config()
        
        print("\n🎉 All YAML configuration example tests passed!")
        print("\nExample configurations validated:")
        print("  ✅ Speed-optimized (50ms target, ONNX backends)")
        print("  ✅ Quality-optimized (200ms target, high-quality models)")
        print("  ✅ CPU-only (300ms target, CPU-friendly settings)")
        print("  ✅ Development (100ms target, debugging-friendly)")
        print("  ✅ Production (100ms target, balanced settings)")
        print("\nDocumentation created:")
        print("  ✅ YAML Configuration Guide (comprehensive documentation)")
        print("  ✅ Config Examples README (usage instructions)")
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())