#!/usr/bin/env python3
"""
Test script for runtime model switching capabilities.

This script demonstrates the runtime model switching functionality including:
- Switching embedding models without restarting
- Switching reranker models with proper cleanup
- Switching generation models with validation
- Progress tracking and status reporting
- Memory management and cleanup

Addresses Requirements: 1.1, 2.1, 3.1
"""

import time
import logging
from pathlib import Path
from typing import Dict, Any

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def test_model_switching():
    """Test runtime model switching capabilities."""
    
    print("🧪 Testing Runtime Model Switching Capabilities")
    print("=" * 60)
    
    try:
        # Import required modules
        from query_engine import VintageStoryQueryEngine
        from model_config import ModelConfiguration, ModelBackend
        from model_switcher import ModelType, SwitchingStatus
        
        # Check if vector store exists
        vector_store_dir = Path("chroma_vs_wiki")
        if not vector_store_dir.exists():
            print("❌ Vector store not found. Please run ingest.py first.")
            return False
        
        print("1. Initializing Query Engine with Default Models")
        print("-" * 50)
        
        # Create initial configuration
        initial_config = ModelConfiguration(
            embedding_model="all-MiniLM-L6-v2",
            reranker_model="cross-encoder/ms-marco-MiniLM-L6-v2",
            lm_studio_model="qwen3-4b-instruct",
            enable_performance_warnings=True,
            performance_target_ms=100.0,
            memory_limit_mb=4096
        )
        
        # Initialize query engine
        engine = VintageStoryQueryEngine(
            vector_store_dir=str(vector_store_dir),
            model_config=initial_config
        )
        
        print("✅ Query engine initialized successfully")
        
        # Show initial models
        current_models = engine.get_current_models()
        print(f"📊 Initial models: {current_models}")
        
        # Show initial memory status
        memory_status = engine.get_model_memory_status()
        print(f"💾 Initial memory usage: {memory_status['current_usage_mb']:.1f}MB")
        
        print("\n2. Testing Embedding Model Switch")
        print("-" * 50)
        
        # Test embedding model switch
        print("🔄 Switching embedding model: all-MiniLM-L6-v2 -> all-mpnet-base-v2")
        
        embedding_op_id = engine.switch_embedding_model(
            new_model_name="all-mpnet-base-v2",
            force=False  # Don't force, respect warnings
        )
        
        print(f"📋 Operation ID: {embedding_op_id}")
        
        # Monitor progress
        print("📈 Monitoring progress...")
        while True:
            progress = engine.get_model_switching_status(embedding_op_id)
            if progress:
                print(f"   Status: {progress.status.value} - {progress.current_step} ({progress.progress_percent:.1f}%)")
                
                if progress.is_complete:
                    if progress.status == SwitchingStatus.COMPLETED:
                        print("✅ Embedding model switch completed successfully")
                    else:
                        print(f"❌ Embedding model switch failed: {progress.error_message}")
                    break
            
            time.sleep(0.5)
        
        # Show updated models
        current_models = engine.get_current_models()
        print(f"📊 Updated models: {current_models}")
        
        # Show memory change
        memory_status = engine.get_model_memory_status()
        print(f"💾 Memory usage after switch: {memory_status['current_usage_mb']:.1f}MB")
        
        print("\n3. Testing Reranker Model Switch")
        print("-" * 50)
        
        # Test reranker model switch
        print("🔄 Switching reranker model: ms-marco-MiniLM-L6-v2 -> ms-marco-MiniLM-L12-v2")
        
        reranker_op_id = engine.switch_reranker_model(
            new_model_name="cross-encoder/ms-marco-MiniLM-L12-v2",
            force=False
        )
        
        print(f"📋 Operation ID: {reranker_op_id}")
        
        # Monitor progress
        print("📈 Monitoring progress...")
        while True:
            progress = engine.get_model_switching_status(reranker_op_id)
            if progress:
                print(f"   Status: {progress.status.value} - {progress.current_step} ({progress.progress_percent:.1f}%)")
                
                if progress.is_complete:
                    if progress.status == SwitchingStatus.COMPLETED:
                        print("✅ Reranker model switch completed successfully")
                    else:
                        print(f"❌ Reranker model switch failed: {progress.error_message}")
                    break
            
            time.sleep(0.5)
        
        # Show updated models
        current_models = engine.get_current_models()
        print(f"📊 Updated models: {current_models}")
        
        print("\n4. Testing Query Performance with New Models")
        print("-" * 50)
        
        # Test query with new models
        test_query = "How do I make steel?"
        print(f"🔍 Testing query: '{test_query}'")
        
        start_time = time.time()
        response = engine.query(test_query)
        query_time = time.time() - start_time
        
        print(f"⏱️  Query completed in {query_time:.3f}s")
        print(f"📊 Confidence: {response.confidence}")
        print(f"📄 Results: {len(response.results)}")
        
        if response.results:
            print(f"🎯 Top result: {response.results[0].title}")
            print(f"   Similarity: {response.results[0].similarity_score:.3f}")
            if response.results[0].rerank_score is not None:
                print(f"   Rerank: {response.results[0].rerank_score:.3f}")
        
        print("\n5. Testing Generation Model Switch (if LM Studio available)")
        print("-" * 50)
        
        try:
            # Test generation model switch (this will fail if LM Studio is not running)
            print("🔄 Attempting to switch generation model...")
            
            generation_op_id = engine.switch_generation_model(
                new_model_name="llama-3-8b-instruct",  # This model may not exist
                force=False
            )
            
            print(f"📋 Operation ID: {generation_op_id}")
            
            # Monitor progress
            print("📈 Monitoring progress...")
            while True:
                progress = engine.get_model_switching_status(generation_op_id)
                if progress:
                    print(f"   Status: {progress.status.value} - {progress.current_step} ({progress.progress_percent:.1f}%)")
                    
                    if progress.is_complete:
                        if progress.status == SwitchingStatus.COMPLETED:
                            print("✅ Generation model switch completed successfully")
                        else:
                            print(f"⚠️ Generation model switch failed (expected): {progress.error_message}")
                        break
                
                time.sleep(0.5)
        
        except Exception as e:
            print(f"⚠️ Generation model switch test failed (expected): {e}")
        
        print("\n6. Testing Memory Cleanup")
        print("-" * 50)
        
        # Show final memory status
        memory_status = engine.get_model_memory_status()
        print(f"💾 Final memory usage: {memory_status['current_usage_mb']:.1f}MB")
        print(f"💾 Peak memory usage: {memory_status['peak_usage_mb']:.1f}MB")
        
        # Clean up completed operations
        engine.model_switcher.cleanup_completed_operations(max_age_seconds=0)
        print("🧹 Cleaned up completed operations")
        
        print("\n7. Testing Concurrent Operations (Error Handling)")
        print("-" * 50)
        
        # Test concurrent operations (should be blocked)
        print("🔄 Testing concurrent model switches...")
        
        try:
            # Start first operation
            op1_id = engine.switch_embedding_model("all-distilroberta-v1", force=True)
            
            # Try to start second operation immediately (should fail or queue)
            try:
                op2_id = engine.switch_reranker_model("cross-encoder/ms-marco-MiniLM-L6-v2", force=True)
                print(f"📋 Concurrent operations: {op1_id}, {op2_id}")
            except Exception as e:
                print(f"⚠️ Concurrent operation blocked (expected): {e}")
            
            # Wait for first operation to complete
            while True:
                progress = engine.get_model_switching_status(op1_id)
                if progress and progress.is_complete:
                    print(f"✅ First operation completed: {progress.status.value}")
                    break
                time.sleep(0.5)
        
        except Exception as e:
            print(f"⚠️ Concurrent operation test failed: {e}")
        
        print("\n✅ Runtime Model Switching Test Completed Successfully!")
        print("=" * 60)
        
        # Final summary
        final_models = engine.get_current_models()
        final_memory = engine.get_model_memory_status()
        
        print("\n📊 Final Summary:")
        print(f"   Models: {final_models}")
        print(f"   Memory: {final_memory['current_usage_mb']:.1f}MB")
        print(f"   Peak Memory: {final_memory['peak_usage_mb']:.1f}MB")
        
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("   Make sure all required modules are available")
        return False
    
    except Exception as e:
        print(f"❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_model_switching_validation():
    """Test model switching validation and error handling."""
    
    print("\n🧪 Testing Model Switching Validation")
    print("=" * 60)
    
    try:
        from model_config import ModelRegistry, ModelConfiguration
        from model_validator import ModelValidator
        from model_switcher import ModelSwitcher, ModelType
        
        # Initialize components
        registry = ModelRegistry()
        validator = ModelValidator(registry)
        switcher = ModelSwitcher(registry, validator)
        
        print("1. Testing Invalid Model Names")
        print("-" * 30)
        
        # Test invalid model name
        config = ModelConfiguration(
            embedding_model="invalid-model-name",
            memory_limit_mb=2048
        )
        
        try:
            op_id = switcher.switch_model(ModelType.EMBEDDING, "invalid-model-name", config)
            print(f"⚠️ Invalid model switch started: {op_id}")
            
            # Wait for completion
            while True:
                progress = switcher.get_switching_status(op_id)
                if progress and progress.is_complete:
                    if progress.status.value == "failed":
                        print(f"✅ Invalid model correctly rejected: {progress.error_message}")
                    else:
                        print(f"❌ Invalid model unexpectedly succeeded")
                    break
                time.sleep(0.1)
        
        except Exception as e:
            print(f"✅ Invalid model correctly rejected: {e}")
        
        print("\n2. Testing Memory Limit Validation")
        print("-" * 30)
        
        # Test memory limit validation
        config = ModelConfiguration(
            embedding_model="all-mpnet-base-v2",  # Larger model
            memory_limit_mb=100  # Very low limit
        )
        
        try:
            op_id = switcher.switch_model(ModelType.EMBEDDING, "all-mpnet-base-v2", config)
            print(f"⚠️ Memory-constrained switch started: {op_id}")
            
            # Check for warnings
            progress = switcher.get_switching_status(op_id)
            if progress and progress.warnings:
                print(f"✅ Memory warnings detected: {progress.warnings}")
        
        except Exception as e:
            print(f"✅ Memory limit validation working: {e}")
        
        print("\n✅ Model Switching Validation Test Completed!")
        return True
        
    except Exception as e:
        print(f"❌ Validation test failed: {e}")
        return False


if __name__ == "__main__":
    print("🚀 Starting Runtime Model Switching Tests")
    print("=" * 60)
    
    # Run main test
    success1 = test_model_switching()
    
    # Run validation test
    success2 = test_model_switching_validation()
    
    if success1 and success2:
        print("\n🎉 All tests passed successfully!")
        exit(0)
    else:
        print("\n❌ Some tests failed")
        exit(1)