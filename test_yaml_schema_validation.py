#!/usr/bin/env python3
"""
Test script for YAML schema validation functionality.

This script tests the YAMLSchemaValidator class and ensures proper
validation of configuration files against the JSON schema.
"""

import tempfile
from pathlib import Path
from yaml_schema_validator import YAMLSchemaValidator, validate_yaml_config, validate_yaml_file


def test_schema_loading():
    """Test that the schema loads correctly."""
    print("🧪 Testing schema loading...")
    
    validator = YAMLSchemaValidator()
    schema_info = validator.get_schema_info()
    
    assert schema_info["available"] == True
    assert "Vintage Story RAG" in schema_info["title"]
    assert schema_info["properties_count"] > 10
    assert schema_info["supports_nested"] == True
    assert schema_info["supports_flat"] == True
    
    print("✅ Schema loading test passed")


def test_valid_nested_config():
    """Test validation of valid nested configuration."""
    print("🧪 Testing valid nested configuration...")
    
    valid_config = {
        "models": {
            "embedding": {
                "name": "all-MiniLM-L6-v2",
                "device": "auto",
                "backend": "pytorch"
            },
            "reranker": {
                "name": "cross-encoder/ms-marco-MiniLM-L6-v2",
                "device": "auto",
                "backend": "pytorch"
            },
            "generation": {
                "lm_studio_url": "http://localhost:1234/v1",
                "model_name": "qwen3-4b-instruct",
                "temperature": 0.7,
                "max_tokens": 500,
                "top_p": 0.8
            }
        },
        "performance": {
            "enable_warnings": True,
            "target_latency_ms": 100.0,
            "memory_limit_mb": 4096
        }
    }
    
    is_valid, errors = validate_yaml_config(valid_config)
    
    assert is_valid == True
    assert len(errors) == 0
    
    print("✅ Valid nested configuration test passed")


def test_valid_flat_config():
    """Test validation of valid flat configuration."""
    print("🧪 Testing valid flat configuration...")
    
    valid_config = {
        "embedding_model": "all-MiniLM-L6-v2",
        "embedding_device": "cuda",
        "embedding_backend": "pytorch",
        "reranker_model": "cross-encoder/ms-marco-MiniLM-L6-v2",
        "lm_studio_url": "http://localhost:1234/v1",
        "lm_studio_model": "qwen3-4b-instruct",
        "llm_temperature": 0.7,
        "performance_target_ms": 100.0
    }
    
    is_valid, errors = validate_yaml_config(valid_config)
    
    assert is_valid == True
    assert len(errors) == 0
    
    print("✅ Valid flat configuration test passed")


def test_invalid_model_name():
    """Test validation with invalid model name."""
    print("🧪 Testing invalid model name...")
    
    invalid_config = {
        "models": {
            "embedding": {
                "name": "invalid-model-name",
                "device": "auto",
                "backend": "pytorch"
            }
        }
    }
    
    is_valid, errors = validate_yaml_config(invalid_config)
    
    assert is_valid == False
    assert len(errors) > 0
    assert "invalid-model-name" in str(errors)
    assert "Valid options:" in str(errors)
    
    print("✅ Invalid model name test passed")


def test_invalid_device():
    """Test validation with invalid device."""
    print("🧪 Testing invalid device...")
    
    invalid_config = {
        "embedding_model": "all-MiniLM-L6-v2",
        "embedding_device": "invalid-device"
    }
    
    is_valid, errors = validate_yaml_config(invalid_config)
    
    assert is_valid == False
    assert len(errors) > 0
    assert "invalid-device" in str(errors)
    
    print("✅ Invalid device test passed")


def test_invalid_numeric_ranges():
    """Test validation with invalid numeric values."""
    print("🧪 Testing invalid numeric ranges...")
    
    invalid_config = {
        "embedding_model": "all-MiniLM-L6-v2",
        "llm_temperature": 5.0,  # Above maximum 2.0
        "llm_top_p": -0.5,       # Below minimum 0.0
        "retrieval_k": 0,        # Below minimum 1
        "memory_limit_mb": 50    # Below minimum 100
    }
    
    # Use comprehensive validation to get all errors
    validator = YAMLSchemaValidator()
    is_valid, errors, warnings = validator.validate_config_comprehensive(invalid_config)
    
    assert is_valid == False
    assert len(errors) >= 4  # Should have multiple errors
    
    # Check that specific range errors are present
    error_text = " ".join(errors)
    assert "above maximum" in error_text or "below minimum" in error_text
    
    print(f"✅ Invalid numeric ranges test passed ({len(errors)} errors found)")


def test_missing_required_fields():
    """Test validation with missing required fields."""
    print("🧪 Testing missing required fields...")
    
    invalid_config = {
        "models": {
            "embedding": {
                "device": "auto",  # Missing required 'name' field
                "backend": "pytorch"
            }
        }
    }
    
    is_valid, errors = validate_yaml_config(invalid_config)
    
    assert is_valid == False
    assert len(errors) > 0
    assert "required" in str(errors).lower() or "missing" in str(errors).lower()
    
    print("✅ Missing required fields test passed")


def test_invalid_url_format():
    """Test validation with invalid URL format."""
    print("🧪 Testing invalid URL format...")
    
    invalid_config = {
        "models": {
            "generation": {
                "lm_studio_url": "invalid-url-format",  # Missing http:// or https://
                "model_name": "test-model"
            }
        }
    }
    
    is_valid, errors = validate_yaml_config(invalid_config)
    
    assert is_valid == False
    assert len(errors) > 0
    assert "pattern" in str(errors).lower() or "format" in str(errors).lower()
    
    print("✅ Invalid URL format test passed")


def test_comprehensive_validation():
    """Test comprehensive validation that collects all errors."""
    print("🧪 Testing comprehensive validation...")
    
    validator = YAMLSchemaValidator()
    
    invalid_config = {
        "models": {
            "embedding": {
                "name": "invalid-model",     # Invalid enum
                "device": "invalid-device",  # Invalid enum
                "backend": "invalid-backend" # Invalid enum
            },
            "generation": {
                "lm_studio_url": "invalid-url",  # Invalid pattern
                "model_name": "",                # Too short
                "temperature": 5.0,              # Above maximum
                "max_tokens": 0,                 # Below minimum
                "top_p": 2.0                     # Above maximum
            }
        }
    }
    
    is_valid, errors, warnings = validator.validate_config_comprehensive(invalid_config)
    
    assert is_valid == False
    assert len(errors) >= 7  # Should collect multiple errors
    
    print(f"✅ Comprehensive validation test passed ({len(errors)} errors collected)")


def test_example_files_validation():
    """Test validation of all example configuration files."""
    print("🧪 Testing example files validation...")
    
    example_files = [
        "config_examples/speed_optimized.yaml",
        "config_examples/quality_optimized.yaml",
        "config_examples/cpu_only.yaml",
        "config_examples/development.yaml",
        "config_examples/production.yaml"
    ]
    
    for file_path in example_files:
        if Path(file_path).exists():
            is_valid, errors, warnings = validate_yaml_file(file_path)
            assert is_valid == True, f"Example file {file_path} should be valid, but got errors: {errors}"
    
    print("✅ Example files validation test passed")


def test_sample_config_validation():
    """Test validation of the main sample configuration."""
    print("🧪 Testing sample configuration validation...")
    
    if Path("model_config_sample.yaml").exists():
        is_valid, errors, warnings = validate_yaml_file("model_config_sample.yaml")
        assert is_valid == True, f"Sample config should be valid, but got errors: {errors}"
    
    print("✅ Sample configuration validation test passed")


def test_invalid_yaml_file():
    """Test validation of invalid YAML file."""
    print("🧪 Testing invalid YAML file...")
    
    invalid_yaml_content = """
models:
  embedding:
    name: "all-MiniLM-L6-v2"
    device: "auto"
  # Invalid YAML - missing closing bracket
  reranker: {
    name: "cross-encoder/ms-marco-MiniLM-L6-v2"
"""
    
    # Create temporary invalid YAML file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        f.write(invalid_yaml_content)
        temp_file = f.name
    
    try:
        is_valid, errors, warnings = validate_yaml_file(temp_file)
        
        assert is_valid == False
        assert len(errors) > 0
        assert "yaml" in str(errors).lower() or "syntax" in str(errors).lower()
        
        print("✅ Invalid YAML file test passed")
        
    finally:
        Path(temp_file).unlink(missing_ok=True)


def test_nonexistent_file():
    """Test validation of nonexistent file."""
    print("🧪 Testing nonexistent file...")
    
    is_valid, errors, warnings = validate_yaml_file("nonexistent_file.yaml")
    
    assert is_valid == False
    assert len(errors) > 0
    assert "not found" in str(errors).lower()
    
    print("✅ Nonexistent file test passed")


def main():
    """Run all schema validation tests."""
    print("🚀 Running YAML Schema Validation tests...\n")
    
    try:
        test_schema_loading()
        test_valid_nested_config()
        test_valid_flat_config()
        test_invalid_model_name()
        test_invalid_device()
        test_invalid_numeric_ranges()
        test_missing_required_fields()
        test_invalid_url_format()
        test_comprehensive_validation()
        test_example_files_validation()
        test_sample_config_validation()
        test_invalid_yaml_file()
        test_nonexistent_file()
        
        print("\n🎉 All YAML schema validation tests passed!")
        print("\nValidation features tested:")
        print("  ✅ Schema loading and information")
        print("  ✅ Valid nested and flat configurations")
        print("  ✅ Invalid model names and devices")
        print("  ✅ Numeric range validation")
        print("  ✅ Required field validation")
        print("  ✅ URL format validation")
        print("  ✅ Comprehensive error collection")
        print("  ✅ Example file validation")
        print("  ✅ Invalid YAML syntax handling")
        print("  ✅ File not found handling")
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())