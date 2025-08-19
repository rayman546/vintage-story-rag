#!/usr/bin/env python3
"""
Test suite for model configuration infrastructure.

This module tests the core dataclasses and their validation logic.
"""

from model_config import (
    ModelConfiguration, ModelInfo, ValidationResult, PerformanceProfile,
    ModelSize, ModelSpeed, ModelBackend
)


def test_model_configuration_defaults():
    """Test ModelConfiguration with default values."""
    config = ModelConfiguration()
    
    # Test default values
    assert config.embedding_model == "all-MiniLM-L6-v2"
    assert config.reranker_model == "cross-encoder/ms-marco-MiniLM-L6-v2"
    assert config.lm_studio_model == "qwen3-4b-instruct"
    assert config.lm_studio_url == "http://localhost:1234/v1"
    assert config.enable_performance_warnings is True
    assert config.performance_target_ms == 100.0
    assert config.config_source == "default"


def test_model_configuration_custom_values():
    """Test ModelConfiguration with custom values."""
    config = ModelConfiguration(
        embedding_model="all-mpnet-base-v2",
        reranker_model="cross-encoder/ms-marco-MiniLM-L12-v2",
        lm_studio_model="llama-3-8b-instruct",
        llm_temperature=0.5,
        retrieval_k=15,
        config_source="cli"
    )
    
    assert config.embedding_model == "all-mpnet-base-v2"
    assert config.reranker_model == "cross-encoder/ms-marco-MiniLM-L12-v2"
    assert config.lm_studio_model == "llama-3-8b-instruct"
    assert config.llm_temperature == 0.5
    assert config.retrieval_k == 15
    assert config.config_source == "cli"


def test_model_configuration_validation():
    """Test ModelConfiguration parameter validation."""
    # Test invalid temperature
    try:
        ModelConfiguration(llm_temperature=3.0)
        assert False, "Should have raised ValueError for invalid temperature"
    except ValueError as e:
        assert "llm_temperature must be between 0.0 and 2.0" in str(e)
    
    # Test invalid max_tokens
    try:
        ModelConfiguration(llm_max_tokens=0)
        assert False, "Should have raised ValueError for invalid max_tokens"
    except ValueError as e:
        assert "llm_max_tokens must be positive" in str(e)
    
    # Test invalid top_p
    try:
        ModelConfiguration(llm_top_p=1.5)
        assert False, "Should have raised ValueError for invalid top_p"
    except ValueError as e:
        assert "llm_top_p must be between 0.0 and 1.0" in str(e)
    
    # Test invalid retrieval_k
    try:
        ModelConfiguration(retrieval_k=0)
        assert False, "Should have raised ValueError for invalid retrieval_k"
    except ValueError as e:
        assert "retrieval_k must be positive" in str(e)
    
    # Test invalid performance_target_ms
    try:
        ModelConfiguration(performance_target_ms=-10)
        assert False, "Should have raised ValueError for invalid performance_target_ms"
    except ValueError as e:
        assert "performance_target_ms must be positive" in str(e)


def test_model_info_creation():
    """Test ModelInfo dataclass creation and validation."""
    model_info = ModelInfo(
        name="all-MiniLM-L6-v2",
        model_type="embedding",
        size=ModelSize.SMALL,
        speed=ModelSpeed.FAST,
        memory_mb=90,
        dimensions=384,
        description="Fast and efficient embedding model",
        recommended_use_cases=["general purpose", "fast retrieval"],
        supports_gpu=True,
        supports_cpu=True
    )
    
    assert model_info.name == "all-MiniLM-L6-v2"
    assert model_info.model_type == "embedding"
    assert model_info.size == ModelSize.SMALL
    assert model_info.speed == ModelSpeed.FAST
    assert model_info.memory_mb == 90
    assert model_info.dimensions == 384
    assert len(model_info.recommended_use_cases) == 2


def test_model_info_validation():
    """Test ModelInfo parameter validation."""
    # Test invalid memory
    try:
        ModelInfo(
            name="test-model",
            model_type="embedding",
            size=ModelSize.SMALL,
            speed=ModelSpeed.FAST,
            memory_mb=-10
        )
        assert False, "Should have raised ValueError for invalid memory_mb"
    except ValueError as e:
        assert "memory_mb must be non-negative" in str(e)
    
    # Test invalid dimensions
    try:
        ModelInfo(
            name="test-model",
            model_type="embedding",
            size=ModelSize.SMALL,
            speed=ModelSpeed.FAST,
            memory_mb=100,
            dimensions=0
        )
        assert False, "Should have raised ValueError for invalid dimensions"
    except ValueError as e:
        assert "dimensions must be positive" in str(e)


def test_validation_result_operations():
    """Test ValidationResult operations and methods."""
    result = ValidationResult()
    
    # Initially valid with no issues
    assert result.is_valid is True
    assert result.has_any_issues() is False
    
    # Add warning - should still be valid but have issues
    result.add_warning("This is a warning")
    assert result.is_valid is True
    assert result.has_any_issues() is True
    assert len(result.warnings) == 1
    
    # Add error - should become invalid
    result.add_error("This is an error")
    assert result.is_valid is False
    assert len(result.errors) == 1
    
    # Add performance warning
    result.add_performance_warning("Model may be slow")
    assert len(result.performance_warnings) == 1
    
    # Add recommendation
    result.add_recommendation("Consider using a faster model")
    assert len(result.recommendations) == 1
    
    # Test summary
    summary = result.get_summary()
    assert "error(s)" in summary
    assert "warning(s)" in summary
    assert "performance warning(s)" in summary


def test_performance_profile_creation():
    """Test PerformanceProfile creation and validation."""
    profile = PerformanceProfile(
        estimated_latency_ms=85.0,
        estimated_memory_mb=512,
        quality_score=0.8,
        compatibility_score=1.0,
        efficiency_score=0.7,
        overall_score=0.75,
        meets_target_latency=True,
        within_memory_limit=True
    )
    
    assert profile.estimated_latency_ms == 85.0
    assert profile.estimated_memory_mb == 512
    assert profile.quality_score == 0.8
    assert profile.meets_target_latency is True
    assert profile.performance_tier == "good"  # Should be calculated in __post_init__


def test_performance_profile_validation():
    """Test PerformanceProfile parameter validation."""
    # Test invalid quality score
    try:
        PerformanceProfile(
            estimated_latency_ms=100.0,
            estimated_memory_mb=512,
            quality_score=1.5
        )
        assert False, "Should have raised ValueError for invalid quality_score"
    except ValueError as e:
        assert "quality_score must be between 0.0 and 1.0" in str(e)
    
    # Test invalid latency
    try:
        PerformanceProfile(
            estimated_latency_ms=-10.0,
            estimated_memory_mb=512
        )
        assert False, "Should have raised ValueError for invalid latency"
    except ValueError as e:
        assert "estimated_latency_ms must be non-negative" in str(e)


def test_performance_profile_tier_calculation():
    """Test performance tier calculation logic."""
    # Optimal performance
    optimal_profile = PerformanceProfile(
        estimated_latency_ms=50.0,
        estimated_memory_mb=256,
        efficiency_score=0.9,
        meets_target_latency=True
    )
    assert optimal_profile.performance_tier == "optimal"
    
    # Good performance
    good_profile = PerformanceProfile(
        estimated_latency_ms=80.0,
        estimated_memory_mb=512,
        efficiency_score=0.7,
        meets_target_latency=True
    )
    assert good_profile.performance_tier == "good"
    
    # Poor performance
    poor_profile = PerformanceProfile(
        estimated_latency_ms=300.0,
        estimated_memory_mb=2048,
        efficiency_score=0.2,
        meets_target_latency=False
    )
    assert poor_profile.performance_tier == "poor"


def test_performance_profile_summary():
    """Test performance profile summary generation."""
    profile = PerformanceProfile(
        estimated_latency_ms=95.0,
        estimated_memory_mb=768,
        quality_score=0.85,
        efficiency_score=0.6,
        overall_score=0.7,
        meets_target_latency=True,
        within_memory_limit=True,
        bottleneck_component="reranking"
    )
    
    summary = profile.get_performance_summary()
    assert "95.0ms" in summary
    assert "768MB" in summary
    assert "0.85" in summary  # quality score
    assert "0.60" in summary  # efficiency score
    assert "0.70" in summary  # overall score
    assert "reranking" in summary  # bottleneck component


if __name__ == "__main__":
    # Run basic tests without pytest
    print("Testing ModelConfiguration...")
    test_model_configuration_defaults()
    test_model_configuration_custom_values()
    print("✅ ModelConfiguration tests passed")
    
    print("Testing ModelInfo...")
    test_model_info_creation()
    print("✅ ModelInfo tests passed")
    
    print("Testing ValidationResult...")
    test_validation_result_operations()
    print("✅ ValidationResult tests passed")
    
    print("Testing PerformanceProfile...")
    test_performance_profile_creation()
    test_performance_profile_tier_calculation()
    test_performance_profile_summary()
    print("✅ PerformanceProfile tests passed")
    
    print("\n🎉 All core infrastructure tests passed!")