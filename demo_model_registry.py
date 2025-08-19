#!/usr/bin/env python3
"""
Demonstration script for the ModelRegistry functionality.

This script shows how to use the ModelRegistry to query models by various criteria
and get performance characteristics and recommendations.
"""

from model_config import ModelRegistry, ModelSize, ModelSpeed


def main():
    """Demonstrate ModelRegistry functionality."""
    print("🚀 Model Registry Demonstration")
    print("=" * 50)
    
    # Initialize the registry
    registry = ModelRegistry()
    
    # Show all available model types
    print("\n📋 Available Model Types:")
    for model_type in registry.get_model_types():
        model_count = len(registry.get_models_by_type(model_type))
        print(f"  • {model_type}: {model_count} models")
    
    # Show all embedding models
    print("\n🔤 Embedding Models:")
    embedding_models = registry.get_models_by_type("embedding")
    for name, info in embedding_models.items():
        print(f"  • {name}")
        print(f"    Size: {info.size.value}, Speed: {info.speed.value}")
        print(f"    Memory: {info.memory_mb}MB, Dimensions: {info.dimensions}")
        print(f"    Latency: {info.avg_latency_ms}ms, Throughput: {info.throughput_queries_per_sec} QPS")
        print()
    
    # Show all reranking models
    print("🔄 Reranking Models:")
    reranker_models = registry.get_models_by_type("reranker")
    for name, info in reranker_models.items():
        print(f"  • {name}")
        print(f"    Size: {info.size.value}, Speed: {info.speed.value}")
        print(f"    Memory: {info.memory_mb}MB, Max Seq Length: {info.max_sequence_length}")
        print(f"    Latency: {info.avg_latency_ms}ms, Throughput: {info.throughput_queries_per_sec} QPS")
        print()
    
    # Show generation models
    print("💬 Generation Models:")
    generation_models = registry.get_models_by_type("generation")
    for name, info in generation_models.items():
        print(f"  • {name}")
        print(f"    Size: {info.size.value}, Speed: {info.speed.value}")
        print(f"    Memory: {info.memory_mb}MB, Max Seq Length: {info.max_sequence_length}")
        print(f"    Latency: {info.avg_latency_ms}ms, Throughput: {info.throughput_queries_per_sec} QPS")
        print()
    
    # Demonstrate filtering by size
    print("🔍 Filtering Examples:")
    print("\nSmall Models (all types):")
    small_models = registry.get_models_by_size(ModelSize.SMALL)
    for name, info in small_models.items():
        print(f"  • {name} ({info.model_type}): {info.memory_mb}MB")
    
    print("\nFast Models (all types):")
    fast_models = registry.get_models_by_speed(ModelSpeed.FAST)
    for name, info in fast_models.items():
        print(f"  • {name} ({info.model_type}): {info.throughput_queries_per_sec} QPS")
    
    print("\nModels under 200MB:")
    low_memory_models = registry.get_models_by_memory_limit(200)
    for name, info in low_memory_models.items():
        print(f"  • {name} ({info.model_type}): {info.memory_mb}MB")
    
    # Demonstrate recommendations
    print("\n💡 Recommendations:")
    
    print("\nFastest Embedding Models:")
    fastest_embedding = registry.get_fastest_models("embedding", limit=2)
    for i, model in enumerate(fastest_embedding, 1):
        print(f"  {i}. {model.name}: {model.throughput_queries_per_sec} QPS")
    
    print("\nSmallest Embedding Models:")
    smallest_embedding = registry.get_smallest_models("embedding", limit=2)
    for i, model in enumerate(smallest_embedding, 1):
        print(f"  {i}. {model.name}: {model.memory_mb}MB")
    
    print("\nRecommended for Speed (Embedding):")
    speed_recommendations = registry.get_recommended_models("embedding", "speed")
    for i, model in enumerate(speed_recommendations, 1):
        print(f"  {i}. {model.name}: {model.speed.value} speed, {model.throughput_queries_per_sec} QPS")
    
    print("\nRecommended for Quality (Embedding):")
    quality_recommendations = registry.get_recommended_models("embedding", "quality")
    for i, model in enumerate(quality_recommendations, 1):
        print(f"  {i}. {model.name}: {model.dimensions} dimensions, {model.size.value} size")
    
    print("\nRecommended for Memory Efficiency (Embedding):")
    memory_recommendations = registry.get_recommended_models("embedding", "memory")
    for i, model in enumerate(memory_recommendations, 1):
        print(f"  {i}. {model.name}: {model.memory_mb}MB")
    
    # Demonstrate performance characteristics lookup
    print("\n📊 Performance Characteristics:")
    model_name = "all-MiniLM-L6-v2"
    perf = registry.get_performance_characteristics("embedding", model_name)
    if perf:
        print(f"\n{model_name}:")
        for key, value in perf.items():
            print(f"  {key}: {value}")
    
    # Show model details
    print("\n📖 Model Details Example:")
    model = registry.get_model("embedding", "all-mpnet-base-v2")
    if model:
        print(f"\nModel: {model.name}")
        print(f"Description: {model.description}")
        print(f"Recommended Use Cases:")
        for use_case in model.recommended_use_cases:
            print(f"  • {use_case}")
        print(f"Performance Notes:")
        for note in model.performance_notes:
            print(f"  • {note}")
        print(f"Compatibility Notes:")
        for note in model.compatibility_notes:
            print(f"  • {note}")
    
    print("\n✅ Model Registry demonstration complete!")


if __name__ == "__main__":
    main()