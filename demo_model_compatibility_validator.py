#!/usr/bin/env python3
"""
Demo script for Model Compatibility Validator

This script demonstrates the comprehensive model compatibility validation system,
showcasing vector store compatibility, dimension checking, hardware validation,
and compatibility recommendations.
"""

import logging
import sys
from pathlib import Path

# Import the compatibility validator
from model_compatibility_validator import (
    ModelCompatibilityValidator, create_compatibility_validator
)
from model_config import ModelConfiguration, ModelRegistry, ModelBackend

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def print_section_header(title: str):
    """Print a formatted section header."""
    print("\n" + "=" * 60)
    print(f" {title}")
    print("=" * 60)


def print_subsection_header(title: str):
    """Print a formatted subsection header."""
    print(f"\n--- {title} ---")


def demo_basic_compatibility_validation():
    """Demonstrate basic compatibility validation."""
    print_section_header("Basic Compatibility Validation")
    
    # Create validator
    validator = create_compatibility_validator()
    
    # Test with default configuration
    print_subsection_header("Default Configuration")
    config = ModelConfiguration()
    
    print(f"Configuration:")
    print(f"  Embedding Model: {config.embedding_model}")
    print(f"  Reranker Model: {config.reranker_model}")
    print(f"  Embedding Backend: {config.embedding_backend.value}")
    print(f"  Reranker Backend: {config.reranker_backend.value}")
    
    result = validator.validate_model_compatibility(config)
    
    print(f"\nValidation Result: {result.get_summary()}")
    
    if result.recommendations:
        print("\nRecommendations:")
        for rec in result.recommendations[:5]:  # Show first 5
            print(f"  ✓ {rec}")
    
    if result.warnings:
        print("\nWarnings:")
        for warning in result.warnings:
            print(f"  ⚠️ {warning}")
    
    if result.compatibility_issues:
        print("\nCompatibility Issues:")
        for issue in result.compatibility_issues:
            print(f"  ❌ {issue}")


def demo_dimension_compatibility():
    """Demonstrate dimension compatibility checking."""
    print_section_header("Dimension Compatibility Testing")
    
    validator = create_compatibility_validator()
    
    # Test different embedding models with different dimensions
    test_models = [
        ("all-MiniLM-L6-v2", "384D - Balanced performance"),
        ("all-mpnet-base-v2", "768D - High quality"),
        ("all-distilroberta-v1", "768D - RoBERTa-based")
    ]
    
    for model_name, description in test_models:
        print_subsection_header(f"Testing {model_name}")
        print(f"Description: {description}")
        
        config = ModelConfiguration(embedding_model=model_name)
        result = validator.validate_model_compatibility(config)
        
        # Show dimension-related feedback
        dimension_feedback = [
            r for r in result.recommendations 
            if "dimensional" in r.lower() or "dimension" in r.lower()
        ]
        
        if dimension_feedback:
            print("Dimension Analysis:")
            for feedback in dimension_feedback:
                print(f"  📏 {feedback}")
        
        # Show performance warnings related to dimensions
        perf_warnings = [
            w for w in result.performance_warnings 
            if "dimensional" in w.lower()
        ]
        
        if perf_warnings:
            print("Performance Considerations:")
            for warning in perf_warnings:
                print(f"  ⚡ {warning}")


def demo_backend_compatibility():
    """Demonstrate backend compatibility checking."""
    print_section_header("Backend Compatibility Testing")
    
    validator = create_compatibility_validator()
    
    # Test different backend combinations
    backend_combinations = [
        (ModelBackend.PYTORCH, ModelBackend.PYTORCH, "PyTorch + PyTorch"),
        (ModelBackend.ONNX, ModelBackend.ONNX, "ONNX + ONNX"),
        (ModelBackend.OPENVINO, ModelBackend.OPENVINO, "OpenVINO + OpenVINO"),
        (ModelBackend.PYTORCH, ModelBackend.ONNX, "Mixed: PyTorch + ONNX")
    ]
    
    for emb_backend, rerank_backend, description in backend_combinations:
        print_subsection_header(f"Testing {description}")
        
        config = ModelConfiguration(
            embedding_backend=emb_backend,
            reranker_backend=rerank_backend
        )
        
        result = validator.validate_model_compatibility(config)
        
        # Show backend-related feedback
        backend_feedback = [
            r for r in result.recommendations 
            if "backend" in r.lower()
        ]
        
        backend_errors = [
            e for e in result.errors 
            if "backend" in e.lower() or "not available" in e.lower()
        ]
        
        if backend_feedback:
            print("Backend Status:")
            for feedback in backend_feedback:
                print(f"  🔧 {feedback}")
        
        if backend_errors:
            print("Backend Issues:")
            for error in backend_errors:
                print(f"  ❌ {error}")


def demo_hardware_compatibility():
    """Demonstrate hardware compatibility checking."""
    print_section_header("Hardware Compatibility Analysis")
    
    validator = create_compatibility_validator()
    
    print_subsection_header("System Hardware Detection")
    print(f"Detected Hardware Type: {validator.hardware_info.value}")
    
    # Test CPU-only configuration
    print_subsection_header("CPU-Only Configuration")
    cpu_config = ModelConfiguration(
        embedding_device="cpu",
        reranker_device="cpu"
    )
    
    result = validator.validate_model_compatibility(cpu_config)
    
    cpu_feedback = [
        r for r in result.recommendations 
        if "cpu" in r.lower()
    ]
    
    if cpu_feedback:
        print("CPU Analysis:")
        for feedback in cpu_feedback:
            print(f"  🖥️ {feedback}")
    
    # Test GPU configuration (if available)
    print_subsection_header("GPU Configuration")
    gpu_config = ModelConfiguration(
        embedding_device="cuda",
        reranker_device="cuda"
    )
    
    result = validator.validate_model_compatibility(gpu_config)
    
    gpu_feedback = [
        r for r in result.recommendations 
        if "gpu" in r.lower() or "cuda" in r.lower()
    ]
    
    gpu_errors = [
        e for e in result.errors 
        if "cuda" in e.lower() or "gpu" in e.lower()
    ]
    
    if gpu_feedback:
        print("GPU Analysis:")
        for feedback in gpu_feedback:
            print(f"  🎮 {feedback}")
    
    if gpu_errors:
        print("GPU Issues:")
        for error in gpu_errors:
            print(f"  ❌ {error}")


def demo_memory_compatibility():
    """Demonstrate memory compatibility checking."""
    print_section_header("Memory Compatibility Analysis")
    
    validator = create_compatibility_validator()
    
    # Test different model size combinations
    model_combinations = [
        ("all-MiniLM-L6-v2", "cross-encoder/ms-marco-MiniLM-L6-v2", "Small + Small"),
        ("all-mpnet-base-v2", "cross-encoder/ms-marco-MiniLM-L12-v2", "Medium + Medium"),
        ("all-distilroberta-v1", "cross-encoder/ms-marco-MiniLM-L12-v2", "Medium + Medium")
    ]
    
    for emb_model, rerank_model, description in model_combinations:
        print_subsection_header(f"Testing {description}")
        print(f"Embedding: {emb_model}")
        print(f"Reranker: {rerank_model}")
        
        config = ModelConfiguration(
            embedding_model=emb_model,
            reranker_model=rerank_model
        )
        
        result = validator.validate_model_compatibility(config)
        
        # Show memory-related feedback
        memory_feedback = [
            r for r in result.recommendations 
            if "memory" in r.lower() or "mb" in r.lower()
        ]
        
        memory_warnings = [
            w for w in result.resource_warnings 
            if "memory" in w.lower()
        ]
        
        memory_errors = [
            e for e in result.errors 
            if "memory" in e.lower()
        ]
        
        if memory_feedback:
            print("Memory Analysis:")
            for feedback in memory_feedback:
                print(f"  💾 {feedback}")
        
        if memory_warnings:
            print("Memory Warnings:")
            for warning in memory_warnings:
                print(f"  ⚠️ {warning}")
        
        if memory_errors:
            print("Memory Issues:")
            for error in memory_errors:
                print(f"  ❌ {error}")


def demo_vector_store_compatibility():
    """Demonstrate vector store compatibility checking."""
    print_section_header("Vector Store Compatibility")
    
    validator = create_compatibility_validator()
    
    print_subsection_header("Checking for Existing Vector Stores")
    
    # Check what vector stores exist
    existing_stores = validator._find_existing_vector_stores()
    
    if existing_stores:
        print(f"Found {len(existing_stores)} existing vector store(s):")
        for store in existing_stores:
            print(f"  📁 Path: {store.path}")
            if store.embedding_dimension:
                print(f"     Dimensions: {store.embedding_dimension}")
            if store.total_vectors:
                print(f"     Vectors: {store.total_vectors}")
            if store.model_name:
                print(f"     Model: {store.model_name}")
    else:
        print("No existing vector stores found.")
    
    # Test compatibility with different embedding models
    print_subsection_header("Testing Model Compatibility")
    
    test_models = ["all-MiniLM-L6-v2", "all-mpnet-base-v2"]
    
    for model_name in test_models:
        print(f"\nTesting with {model_name}:")
        
        config = ModelConfiguration(embedding_model=model_name)
        result = validator.validate_model_compatibility(config)
        
        # Show vector store related feedback
        vs_feedback = [
            r for r in result.recommendations 
            if "vector store" in r.lower() or "dimensions match" in r.lower()
        ]
        
        vs_issues = [
            i for i in result.compatibility_issues 
            if "vector store" in i.lower() or "dimension mismatch" in i.lower()
        ]
        
        if vs_feedback:
            for feedback in vs_feedback:
                print(f"  ✓ {feedback}")
        
        if vs_issues:
            for issue in vs_issues:
                print(f"  ❌ {issue}")


def demo_compatibility_matrix():
    """Demonstrate compatibility matrix documentation."""
    print_section_header("Compatibility Matrix Documentation")
    
    validator = create_compatibility_validator()
    
    # Generate and display compatibility matrix documentation
    doc = validator.get_compatibility_matrix_documentation()
    
    # Show first part of the documentation
    lines = doc.split('\n')
    for line in lines[:50]:  # Show first 50 lines
        print(line)
    
    if len(lines) > 50:
        print(f"\n... (showing first 50 lines of {len(lines)} total lines)")
        print("Full documentation available via get_compatibility_matrix_documentation()")


def demo_comprehensive_validation():
    """Demonstrate comprehensive validation with multiple scenarios."""
    print_section_header("Comprehensive Validation Scenarios")
    
    validator = create_compatibility_validator()
    
    # Scenario 1: Optimal configuration
    print_subsection_header("Scenario 1: Optimal Configuration")
    optimal_config = ModelConfiguration(
        embedding_model="all-MiniLM-L6-v2",
        reranker_model="cross-encoder/ms-marco-MiniLM-L6-v2",
        embedding_backend=ModelBackend.PYTORCH,
        reranker_backend=ModelBackend.PYTORCH,
        embedding_device="auto",
        reranker_device="auto"
    )
    
    result = validator.validate_model_compatibility(optimal_config)
    print(f"Result: {result.get_summary()}")
    
    # Scenario 2: High-performance configuration
    print_subsection_header("Scenario 2: High-Performance Configuration")
    performance_config = ModelConfiguration(
        embedding_model="all-mpnet-base-v2",
        reranker_model="cross-encoder/ms-marco-MiniLM-L12-v2",
        embedding_backend=ModelBackend.ONNX,
        reranker_backend=ModelBackend.ONNX,
        embedding_device="cuda",
        reranker_device="cuda"
    )
    
    result = validator.validate_model_compatibility(performance_config)
    print(f"Result: {result.get_summary()}")
    
    # Show key recommendations for each scenario
    if result.recommendations:
        print("Key Recommendations:")
        for rec in result.recommendations[:3]:
            print(f"  • {rec}")


def main():
    """Run all compatibility validation demos."""
    print("🔧 Model Compatibility Validator Demo")
    print("=" * 60)
    print("This demo showcases comprehensive model compatibility validation")
    print("including vector store compatibility, dimension checking, hardware")
    print("validation, and compatibility recommendations.")
    
    try:
        # Run all demo sections
        demo_basic_compatibility_validation()
        demo_dimension_compatibility()
        demo_backend_compatibility()
        demo_hardware_compatibility()
        demo_memory_compatibility()
        demo_vector_store_compatibility()
        demo_compatibility_matrix()
        demo_comprehensive_validation()
        
        print_section_header("Demo Complete")
        print("✅ All compatibility validation demos completed successfully!")
        print("\nThe Model Compatibility Validator provides:")
        print("  • Vector store compatibility checking")
        print("  • Dimension mismatch detection")
        print("  • Model format compatibility validation")
        print("  • Hardware compatibility analysis")
        print("  • Comprehensive compatibility recommendations")
        
    except Exception as e:
        logger.error(f"Demo failed with error: {e}")
        print(f"\n❌ Demo failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()