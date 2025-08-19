#!/usr/bin/env python3
"""
Test suite for model configuration infrastructure.

This module tests the core dataclasses and their validation logic.
"""

from model_config import (
    ModelConfiguration, ModelInfo, ValidationResult, PerformanceProfile,
    ModelRegistry, ModelSize, ModelSpeed, ModelBackend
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


def test_model_registry_initialization():
    """Test ModelRegistry initialization and basic functionality."""
    registry = ModelRegistry()
    
    # Test that all model types are initialized
    model_types = registry.get_model_types()
    assert "embedding" in model_types
    assert "reranker" in model_types
    assert "generation" in model_types
    
    # Test that required models are present
    embedding_models = registry.get_models_by_type("embedding")
    assert "all-MiniLM-L6-v2" in embedding_models
    assert "all-mpnet-base-v2" in embedding_models
    assert "all-distilroberta-v1" in embedding_models
    
    reranker_models = registry.get_models_by_type("reranker")
    assert "cross-encoder/ms-marco-MiniLM-L6-v2" in reranker_models
    assert "cross-encoder/ms-marco-MiniLM-L12-v2" in reranker_models
    
    generation_models = registry.get_models_by_type("generation")
    assert "qwen3-4b-instruct" in generation_models


def test_model_registry_get_model():
    """Test getting specific models from the registry."""
    registry = ModelRegistry()
    
    # Test getting existing model
    model = registry.get_model("embedding", "all-MiniLM-L6-v2")
    assert model is not None
    assert model.name == "all-MiniLM-L6-v2"
    assert model.model_type == "embedding"
    assert model.size == ModelSize.SMALL
    assert model.speed == ModelSpeed.FAST
    assert model.dimensions == 384
    
    # Test getting non-existent model
    model = registry.get_model("embedding", "non-existent-model")
    assert model is None
    
    # Test getting model with invalid type
    model = registry.get_model("invalid-type", "all-MiniLM-L6-v2")
    assert model is None


def test_model_registry_filter_by_size():
    """Test filtering models by size category."""
    registry = ModelRegistry()
    
    # Test getting small models
    small_models = registry.get_models_by_size(ModelSize.SMALL)
    assert len(small_models) >= 2  # Should have at least MiniLM-L6-v2 and ms-marco-MiniLM-L6-v2
    
    # Test getting small embedding models only
    small_embedding_models = registry.get_models_by_size(ModelSize.SMALL, "embedding")
    assert "all-MiniLM-L6-v2" in small_embedding_models
    assert len(small_embedding_models) >= 1
    
    # Test getting medium models
    medium_models = registry.get_models_by_size(ModelSize.MEDIUM)
    assert len(medium_models) >= 3  # Should have mpnet, distilroberta, and qwen3


def test_model_registry_filter_by_speed():
    """Test filtering models by speed category."""
    registry = ModelRegistry()
    
    # Test getting fast models
    fast_models = registry.get_models_by_speed(ModelSpeed.FAST)
    assert len(fast_models) >= 2  # Should have at least MiniLM models
    
    # Test getting fast embedding models only
    fast_embedding_models = registry.get_models_by_speed(ModelSpeed.FAST, "embedding")
    assert "all-MiniLM-L6-v2" in fast_embedding_models
    
    # Test getting medium speed models
    medium_models = registry.get_models_by_speed(ModelSpeed.MEDIUM)
    assert len(medium_models) >= 3  # Should have mpnet, distilroberta, and others


def test_model_registry_filter_by_memory():
    """Test filtering models by memory limit."""
    registry = ModelRegistry()
    
    # Test getting models under 200MB
    small_memory_models = registry.get_models_by_memory_limit(200)
    model_names = list(small_memory_models.keys())
    assert "all-MiniLM-L6-v2" in model_names
    assert "cross-encoder/ms-marco-MiniLM-L6-v2" in model_names
    assert "cross-encoder/ms-marco-MiniLM-L12-v2" in model_names
    
    # Test getting embedding models under 500MB
    embedding_models_500mb = registry.get_models_by_memory_limit(500, "embedding")
    assert "all-MiniLM-L6-v2" in embedding_models_500mb
    assert "all-mpnet-base-v2" in embedding_models_500mb
    assert "all-distilroberta-v1" in embedding_models_500mb
    
    # Test very restrictive memory limit
    tiny_memory_models = registry.get_models_by_memory_limit(50)
    assert len(tiny_memory_models) == 0  # No models should fit in 50MB


def test_model_registry_get_fastest_models():
    """Test getting fastest models by type."""
    registry = ModelRegistry()
    
    # Test getting fastest embedding models
    fastest_embedding = registry.get_fastest_models("embedding", limit=2)
    assert len(fastest_embedding) <= 2
    assert fastest_embedding[0].model_type == "embedding"
    
    # The fastest should be MiniLM-L6-v2 based on throughput
    fastest_names = [model.name for model in fastest_embedding]
    assert "all-MiniLM-L6-v2" in fastest_names
    
    # Test getting fastest reranker models
    fastest_reranker = registry.get_fastest_models("reranker", limit=1)
    assert len(fastest_reranker) == 1
    assert fastest_reranker[0].model_type == "reranker"


def test_model_registry_get_smallest_models():
    """Test getting smallest models by memory usage."""
    registry = ModelRegistry()
    
    # Test getting smallest embedding models
    smallest_embedding = registry.get_smallest_models("embedding", limit=2)
    assert len(smallest_embedding) <= 2
    assert smallest_embedding[0].model_type == "embedding"
    
    # The smallest should be MiniLM-L6-v2 (90MB)
    assert smallest_embedding[0].name == "all-MiniLM-L6-v2"
    assert smallest_embedding[0].memory_mb == 90
    
    # Test getting smallest reranker models
    smallest_reranker = registry.get_smallest_models("reranker", limit=1)
    assert len(smallest_reranker) == 1
    assert smallest_reranker[0].name == "cross-encoder/ms-marco-MiniLM-L6-v2"


def test_model_registry_get_recommended_models():
    """Test getting recommended models for different use cases."""
    registry = ModelRegistry()
    
    # Test general recommendations
    general_embedding = registry.get_recommended_models("embedding", "general")
    assert len(general_embedding) <= 3
    assert general_embedding[0].model_type == "embedding"
    
    # Test speed-focused recommendations
    speed_embedding = registry.get_recommended_models("embedding", "speed")
    assert len(speed_embedding) <= 3
    # Should prioritize fast models
    assert speed_embedding[0].speed == ModelSpeed.FAST
    
    # Test quality-focused recommendations
    quality_embedding = registry.get_recommended_models("embedding", "quality")
    assert len(quality_embedding) <= 3
    # Should prioritize larger models with higher dimensions
    quality_names = [model.name for model in quality_embedding]
    assert "all-mpnet-base-v2" in quality_names or "all-distilroberta-v1" in quality_names
    
    # Test memory-focused recommendations
    memory_embedding = registry.get_recommended_models("embedding", "memory")
    assert len(memory_embedding) <= 3
    # Should prioritize smaller models
    assert memory_embedding[0].memory_mb <= memory_embedding[-1].memory_mb


def test_model_registry_availability_checks():
    """Test model availability checking methods."""
    registry = ModelRegistry()
    
    # Test existing models
    assert registry.is_model_available("embedding", "all-MiniLM-L6-v2") is True
    assert registry.is_model_available("reranker", "cross-encoder/ms-marco-MiniLM-L6-v2") is True
    assert registry.is_model_available("generation", "qwen3-4b-instruct") is True
    
    # Test non-existent models
    assert registry.is_model_available("embedding", "non-existent-model") is False
    assert registry.is_model_available("invalid-type", "any-model") is False


def test_model_registry_get_model_names():
    """Test getting model names with and without type filtering."""
    registry = ModelRegistry()
    
    # Test getting all model names
    all_names = registry.get_model_names()
    assert "all-MiniLM-L6-v2" in all_names
    assert "cross-encoder/ms-marco-MiniLM-L6-v2" in all_names
    assert "qwen3-4b-instruct" in all_names
    assert len(all_names) >= 6  # Should have at least 6 models total
    
    # Test getting embedding model names only
    embedding_names = registry.get_model_names("embedding")
    assert "all-MiniLM-L6-v2" in embedding_names
    assert "all-mpnet-base-v2" in embedding_names
    assert "all-distilroberta-v1" in embedding_names
    assert len(embedding_names) == 3
    
    # Test getting reranker model names only
    reranker_names = registry.get_model_names("reranker")
    assert "cross-encoder/ms-marco-MiniLM-L6-v2" in reranker_names
    assert "cross-encoder/ms-marco-MiniLM-L12-v2" in reranker_names
    assert len(reranker_names) == 2


def test_model_registry_performance_characteristics():
    """Test getting performance characteristics for models."""
    registry = ModelRegistry()
    
    # Test getting performance characteristics for existing model
    perf = registry.get_performance_characteristics("embedding", "all-MiniLM-L6-v2")
    assert perf is not None
    assert perf["memory_mb"] == 90
    assert perf["dimensions"] == 384
    assert perf["size"] == "small"
    assert perf["speed"] == "fast"
    assert perf["avg_latency_ms"] == 15.0
    assert perf["throughput_qps"] == 14200
    
    # Test getting performance characteristics for non-existent model
    perf = registry.get_performance_characteristics("embedding", "non-existent")
    assert perf is None
    
    # Test getting performance characteristics for reranker
    perf = registry.get_performance_characteristics("reranker", "cross-encoder/ms-marco-MiniLM-L6-v2")
    assert perf is not None
    assert perf["memory_mb"] == 90
    assert perf["dimensions"] is None  # Rerankers don't have dimensions
    assert perf["max_sequence_length"] == 512


def test_model_registry_model_metadata_completeness():
    """Test that all registered models have complete metadata."""
    registry = ModelRegistry()
    
    all_models = registry.get_all_models()
    
    for model_type, models in all_models.items():
        for model_name, model_info in models.items():
            # Test required fields
            assert model_info.name == model_name
            assert model_info.model_type == model_type
            assert isinstance(model_info.size, ModelSize)
            assert isinstance(model_info.speed, ModelSpeed)
            assert model_info.memory_mb > 0
            assert len(model_info.description) > 0
            assert len(model_info.recommended_use_cases) > 0
            assert len(model_info.performance_notes) > 0
            assert len(model_info.compatibility_notes) > 0
            
            # Test model-type specific fields
            if model_type == "embedding":
                assert model_info.dimensions is not None
                assert model_info.dimensions > 0
            
            # Test performance characteristics
            assert model_info.avg_latency_ms is not None
            assert model_info.avg_latency_ms > 0
            assert model_info.throughput_queries_per_sec is not None
            assert model_info.throughput_queries_per_sec > 0
            
            # Test hardware support
            assert isinstance(model_info.supports_gpu, bool)
            assert isinstance(model_info.supports_cpu, bool)
            assert model_info.supports_cpu or model_info.supports_gpu  # At least one should be supported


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
    
    print("Testing ModelRegistry...")
    test_model_registry_initialization()
    test_model_registry_get_model()
    test_model_registry_filter_by_size()
    test_model_registry_filter_by_speed()
    test_model_registry_filter_by_memory()
    test_model_registry_get_fastest_models()
    test_model_registry_get_smallest_models()
    test_model_registry_get_recommended_models()
    test_model_registry_availability_checks()
    test_model_registry_get_model_names()
    test_model_registry_performance_characteristics()
    test_model_registry_model_metadata_completeness()
    print("✅ ModelRegistry tests passed")
    
    print("\n🎉 All model configuration tests passed!")