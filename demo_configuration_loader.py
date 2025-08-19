#!/usr/bin/env python3
"""
Demonstration of ConfigurationLoader functionality.

This script shows how to use the ConfigurationLoader to load model configuration
from multiple sources with proper precedence handling.
"""

import os
from model_config import ConfigurationLoader


def demo_basic_usage():
    """Demonstrate basic configuration loading."""
    print("🔧 Basic Configuration Loading Demo")
    print("=" * 50)
    
    loader = ConfigurationLoader()
    
    # Load default configuration
    print("\n1. Loading default configuration:")
    config = loader.load_configuration()
    print(f"   Embedding model: {config.embedding_model}")
    print(f"   Reranker model: {config.reranker_model}")
    print(f"   LM Studio URL: {config.lm_studio_url}")
    print(f"   Configuration source: {config.config_source}")


def demo_yaml_configuration():
    """Demonstrate YAML configuration loading."""
    print("\n\n🔧 YAML Configuration Demo")
    print("=" * 50)
    
    loader = ConfigurationLoader()
    
    # Load from sample YAML file
    print("\n2. Loading from YAML file (model_config_sample.yaml):")
    try:
        config = loader.load_configuration(config_file_path="model_config_sample.yaml")
        print(f"   Embedding model: {config.embedding_model}")
        print(f"   Reranker model: {config.reranker_model}")
        print(f"   LM Studio URL: {config.lm_studio_url}")
        print(f"   Temperature: {config.llm_temperature}")
        print(f"   Configuration source: {config.config_source}")
    except FileNotFoundError:
        print("   ⚠️ Sample YAML file not found, skipping...")


def demo_environment_variables():
    """Demonstrate environment variable configuration."""
    print("\n\n🔧 Environment Variable Demo")
    print("=" * 50)
    
    # Set some environment variables
    print("\n3. Setting environment variables:")
    env_vars = {
        "VINTAGE_STORY_EMBEDDING_MODEL": "all-mpnet-base-v2",
        "VINTAGE_STORY_LLM_TEMPERATURE": "0.3",
        "VINTAGE_STORY_MEMORY_LIMIT_MB": "2048"
    }
    
    for key, value in env_vars.items():
        os.environ[key] = value
        print(f"   {key}={value}")
    
    try:
        loader = ConfigurationLoader()
        config = loader.load_configuration()
        
        print("\n   Loaded configuration:")
        print(f"   Embedding model: {config.embedding_model}")
        print(f"   Temperature: {config.llm_temperature}")
        print(f"   Memory limit: {config.memory_limit_mb}MB")
        print(f"   Configuration source: {config.config_source}")
        
    finally:
        # Clean up environment variables
        for key in env_vars:
            if key in os.environ:
                del os.environ[key]


def demo_cli_arguments():
    """Demonstrate CLI argument configuration."""
    print("\n\n🔧 CLI Arguments Demo")
    print("=" * 50)
    
    loader = ConfigurationLoader()
    
    # Simulate CLI arguments
    print("\n4. Simulating CLI arguments:")
    cli_args = {
        "embedding_model": "all-distilroberta-v1",
        "embedding_device": "cuda",
        "reranker_model": "cross-encoder/ms-marco-MiniLM-L12-v2",
        "lm_studio_url": "http://localhost:8080/v1",
        "model": "custom-model",
        "performance_target_ms": 50.0
    }
    
    for key, value in cli_args.items():
        print(f"   --{key.replace('_', '-')} {value}")
    
    config = loader.load_configuration(cli_args=cli_args)
    
    print("\n   Loaded configuration:")
    print(f"   Embedding model: {config.embedding_model}")
    print(f"   Embedding device: {config.embedding_device}")
    print(f"   Reranker model: {config.reranker_model}")
    print(f"   LM Studio URL: {config.lm_studio_url}")
    print(f"   LM Studio model: {config.lm_studio_model}")
    print(f"   Performance target: {config.performance_target_ms}ms")
    print(f"   Configuration source: {config.config_source}")


def demo_precedence():
    """Demonstrate configuration precedence."""
    print("\n\n🔧 Configuration Precedence Demo")
    print("=" * 50)
    
    print("\n5. Demonstrating precedence (CLI > env > file > default):")
    
    # Set environment variable
    os.environ["VINTAGE_STORY_EMBEDDING_MODEL"] = "env-model"
    print("   Environment: VINTAGE_STORY_EMBEDDING_MODEL=env-model")
    
    # CLI argument (should override environment)
    cli_args = {"embedding_model": "cli-model"}
    print("   CLI argument: --embedding-model cli-model")
    
    try:
        loader = ConfigurationLoader()
        config = loader.load_configuration(cli_args=cli_args)
        
        print(f"\n   Final embedding model: {config.embedding_model}")
        print(f"   (CLI argument took precedence over environment variable)")
        print(f"   Configuration source: {config.config_source}")
        
    finally:
        if "VINTAGE_STORY_EMBEDDING_MODEL" in os.environ:
            del os.environ["VINTAGE_STORY_EMBEDDING_MODEL"]


def demo_validation():
    """Demonstrate configuration validation and sanitization."""
    print("\n\n🔧 Configuration Validation Demo")
    print("=" * 50)
    
    print("\n6. Demonstrating validation and sanitization:")
    
    # Invalid values that will be sanitized
    cli_args = {
        "llm_temperature": 5.0,  # Too high, will be clamped
        "llm_top_p": -0.5,       # Too low, will be clamped
        "embedding_device": "gpu",  # Will be converted to "cuda"
        "lm_studio_url": "localhost:1234"  # Missing protocol, will be added
    }
    
    print("   Input values (some invalid):")
    for key, value in cli_args.items():
        print(f"     {key}: {value}")
    
    loader = ConfigurationLoader()
    config = loader.load_configuration(cli_args=cli_args)
    
    print("\n   Sanitized values:")
    print(f"     llm_temperature: {config.llm_temperature} (clamped to max 2.0)")
    print(f"     llm_top_p: {config.llm_top_p} (clamped to min 0.0)")
    print(f"     embedding_device: {config.embedding_device} (converted gpu -> cuda)")
    print(f"     lm_studio_url: {config.lm_studio_url} (added http:// protocol)")


def demo_save_configuration():
    """Demonstrate saving configuration to file."""
    print("\n\n🔧 Configuration Saving Demo")
    print("=" * 50)
    
    print("\n7. Saving configuration to file:")
    
    loader = ConfigurationLoader()
    
    # Create a custom configuration
    config = loader.load_configuration(cli_args={
        "embedding_model": "all-mpnet-base-v2",
        "reranker_model": "cross-encoder/ms-marco-MiniLM-L12-v2",
        "llm_temperature": 0.3,
        "performance_target_ms": 75.0
    })
    
    # Save to file
    output_file = "demo_saved_config.yaml"
    loader.save_configuration(config, output_file)
    print(f"   Configuration saved to: {output_file}")
    
    # Load it back to verify
    loaded_config = loader.load_configuration(config_file_path=output_file)
    print(f"   Verified: embedding_model = {loaded_config.embedding_model}")
    print(f"   Verified: llm_temperature = {loaded_config.llm_temperature}")


def main():
    """Run all configuration demos."""
    print("🚀 ConfigurationLoader Demonstration")
    print("=" * 60)
    print("This demo shows how to use the ConfigurationLoader to manage")
    print("model configuration from multiple sources with proper precedence.")
    
    demo_basic_usage()
    demo_yaml_configuration()
    demo_environment_variables()
    demo_cli_arguments()
    demo_precedence()
    demo_validation()
    demo_save_configuration()
    
    print("\n\n🎉 Configuration demonstration complete!")
    print("\nKey features demonstrated:")
    print("  ✅ Multiple configuration sources (default, file, env, CLI)")
    print("  ✅ Proper precedence handling (CLI > env > file > default)")
    print("  ✅ YAML file support with nested and flat structures")
    print("  ✅ Environment variable parsing with type conversion")
    print("  ✅ Configuration validation and sanitization")
    print("  ✅ Configuration saving and loading")
    print("\nFor more details, see the ConfigurationLoader class in model_config.py")


if __name__ == "__main__":
    main()