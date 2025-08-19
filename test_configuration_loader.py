#!/usr/bin/env python3
"""
Test script for ConfigurationLoader functionality.

This script demonstrates and tests the configuration loading system
with multiple sources and proper precedence handling.
"""

import os
import tempfile
from pathlib import Path
from model_config import ConfigurationLoader, ModelConfiguration


def test_default_configuration():
    """Test loading default configuration."""
    print("🧪 Testing default configuration...")
    
    loader = ConfigurationLoader()
    config = loader.load_configuration()
    
    assert config.embedding_model == "all-MiniLM-L6-v2"
    assert config.reranker_model == "cross-encoder/ms-marco-MiniLM-L6-v2"
    assert config.lm_studio_url == "http://localhost:1234/v1"
    assert config.lm_studio_model == "qwen3-4b-instruct"
    assert config.config_source == "default"
    
    print("✅ Default configuration test passed")


def test_environment_variables():
    """Test loading configuration from environment variables."""
    print("🧪 Testing environment variable configuration...")
    
    # Set test environment variables
    test_env_vars = {
        "VINTAGE_STORY_EMBEDDING_MODEL": "all-mpnet-base-v2",
        "VINTAGE_STORY_RERANKER_MODEL": "cross-encoder/ms-marco-MiniLM-L12-v2",
        "VINTAGE_STORY_LLM_TEMPERATURE": "0.5",
        "VINTAGE_STORY_MEMORY_LIMIT_MB": "2048",
        "VINTAGE_STORY_ENABLE_PERFORMANCE_WARNINGS": "false"
    }
    
    # Set environment variables
    for key, value in test_env_vars.items():
        os.environ[key] = value
    
    try:
        loader = ConfigurationLoader()
        config = loader.load_configuration()
        
        assert config.embedding_model == "all-mpnet-base-v2"
        assert config.reranker_model == "cross-encoder/ms-marco-MiniLM-L12-v2"
        assert config.llm_temperature == 0.5
        assert config.memory_limit_mb == 2048
        assert config.enable_performance_warnings == False
        assert config.config_source == "environment"
        
        print("✅ Environment variable configuration test passed")
        
    finally:
        # Clean up environment variables
        for key in test_env_vars:
            if key in os.environ:
                del os.environ[key]


def test_yaml_configuration():
    """Test loading configuration from YAML file."""
    print("🧪 Testing YAML file configuration...")
    
    yaml_content = """
models:
  embedding:
    name: "all-distilroberta-v1"
    device: "cuda"
    backend: "onnx"
  reranker:
    name: "cross-encoder/ms-marco-MiniLM-L12-v2"
    device: "cuda"
    backend: "onnx"
  generation:
    lm_studio_url: "http://localhost:8080/v1"
    model_name: "custom-model"
    temperature: 0.3
    max_tokens: 1000

performance:
  target_latency_ms: 50.0
  memory_limit_mb: 8192
"""
    
    # Create temporary YAML file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        f.write(yaml_content)
        temp_file = f.name
    
    try:
        loader = ConfigurationLoader()
        config = loader.load_configuration(config_file_path=temp_file)
        
        assert config.embedding_model == "all-distilroberta-v1"
        assert config.embedding_device == "cuda"
        assert config.embedding_backend.value == "onnx"
        assert config.reranker_model == "cross-encoder/ms-marco-MiniLM-L12-v2"
        assert config.lm_studio_url == "http://localhost:8080/v1"
        assert config.lm_studio_model == "custom-model"
        assert config.llm_temperature == 0.3
        assert config.llm_max_tokens == 1000
        assert config.performance_target_ms == 50.0
        assert config.memory_limit_mb == 8192
        assert config.config_source == "file"
        
        print("✅ YAML file configuration test passed")
        
    finally:
        # Clean up temporary file
        Path(temp_file).unlink(missing_ok=True)


def test_cli_arguments():
    """Test loading configuration from CLI arguments."""
    print("🧪 Testing CLI argument configuration...")
    
    cli_args = {
        "embedding_model": "all-mpnet-base-v2",
        "embedding_device": "cpu",
        "reranker_model": "cross-encoder/ms-marco-MiniLM-L12-v2",
        "lm_studio_url": "http://localhost:9999/v1",
        "model": "test-model",
        "performance_target_ms": 200.0
    }
    
    loader = ConfigurationLoader()
    config = loader.load_configuration(cli_args=cli_args)
    
    assert config.embedding_model == "all-mpnet-base-v2"
    assert config.embedding_device == "cpu"
    assert config.reranker_model == "cross-encoder/ms-marco-MiniLM-L12-v2"
    assert config.lm_studio_url == "http://localhost:9999/v1"
    assert config.lm_studio_model == "test-model"
    assert config.performance_target_ms == 200.0
    assert config.config_source == "cli"
    
    print("✅ CLI argument configuration test passed")


def test_configuration_precedence():
    """Test configuration precedence (CLI > env > file > default)."""
    print("🧪 Testing configuration precedence...")
    
    # Create YAML file
    yaml_content = """
embedding_model: "file-model"
llm_temperature: 0.8
memory_limit_mb: 1024
"""
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        f.write(yaml_content)
        temp_file = f.name
    
    # Set environment variable
    os.environ["VINTAGE_STORY_EMBEDDING_MODEL"] = "env-model"
    os.environ["VINTAGE_STORY_LLM_TEMPERATURE"] = "0.6"
    
    # CLI arguments (highest precedence)
    cli_args = {
        "embedding_model": "cli-model"
    }
    
    try:
        loader = ConfigurationLoader()
        config = loader.load_configuration(
            cli_args=cli_args,
            config_file_path=temp_file
        )
        
        # CLI should override everything
        assert config.embedding_model == "cli-model"
        
        # Environment should override file
        assert config.llm_temperature == 0.6
        
        # File should override default
        assert config.memory_limit_mb == 1024
        
        # Default should be used when not specified elsewhere
        assert config.reranker_model == "cross-encoder/ms-marco-MiniLM-L6-v2"
        
        assert config.config_source == "cli"
        
        print("✅ Configuration precedence test passed")
        
    finally:
        # Clean up
        Path(temp_file).unlink(missing_ok=True)
        if "VINTAGE_STORY_EMBEDDING_MODEL" in os.environ:
            del os.environ["VINTAGE_STORY_EMBEDDING_MODEL"]
        if "VINTAGE_STORY_LLM_TEMPERATURE" in os.environ:
            del os.environ["VINTAGE_STORY_LLM_TEMPERATURE"]


def test_configuration_validation():
    """Test configuration validation and sanitization."""
    print("🧪 Testing configuration validation...")
    
    # Test invalid values that should be sanitized
    cli_args = {
        "llm_temperature": 5.0,  # Should be clamped to 2.0
        "llm_top_p": -0.5,       # Should be clamped to 0.0
        "memory_limit_mb": 50,   # Should be clamped to 100
        "embedding_device": "gpu",  # Should be converted to "cuda"
        "lm_studio_url": "localhost:1234"  # Should get http:// prefix
    }
    
    loader = ConfigurationLoader()
    config = loader.load_configuration(cli_args=cli_args)
    
    assert config.llm_temperature == 2.0
    assert config.llm_top_p == 0.0
    assert config.memory_limit_mb == 100
    assert config.embedding_device == "cuda"
    assert config.lm_studio_url == "http://localhost:1234"
    
    print("✅ Configuration validation test passed")


def test_save_configuration():
    """Test saving configuration to YAML file."""
    print("🧪 Testing configuration saving...")
    
    # Create a configuration
    loader = ConfigurationLoader()
    config = loader.load_configuration(cli_args={
        "embedding_model": "test-model",
        "llm_temperature": 0.5
    })
    
    # Save to temporary file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        temp_file = f.name
    
    try:
        loader.save_configuration(config, temp_file)
        
        # Load it back and verify
        loaded_config = loader.load_configuration(config_file_path=temp_file)
        
        assert loaded_config.embedding_model == "test-model"
        assert loaded_config.llm_temperature == 0.5
        
        print("✅ Configuration saving test passed")
        
    finally:
        Path(temp_file).unlink(missing_ok=True)


def main():
    """Run all configuration loader tests."""
    print("🚀 Running ConfigurationLoader tests...\n")
    
    try:
        test_default_configuration()
        test_environment_variables()
        test_yaml_configuration()
        test_cli_arguments()
        test_configuration_precedence()
        test_configuration_validation()
        test_save_configuration()
        
        print("\n🎉 All ConfigurationLoader tests passed!")
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())