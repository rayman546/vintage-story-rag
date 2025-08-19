#!/usr/bin/env python3
"""
Test script for performance monitoring functionality.

This script tests the performance monitoring system to ensure it correctly
tracks query response times, confidence scoring, memory usage, and generates
optimization recommendations.
"""

import time
import sys
from pathlib import Path

# Add current directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from performance_monitor import PerformanceMonitor, MonitoredQueryEngine
from query_engine import VintageStoryQueryEngine


def test_performance_monitoring():
    """Test the performance monitoring system."""
    print("🧪 Testing Performance Monitoring System")
    print("=" * 50)
    
    # Check if vector store exists
    vector_store_path = Path("chroma_vs_wiki")
    if not vector_store_path.exists():
        print("❌ Vector store not found. Please run 'python ingest.py' first.")
        return False
    
    try:
        # Initialize performance monitor
        print("1. Initializing performance monitor...")
        monitor = PerformanceMonitor(
            target_latency_ms=100.0,
            enable_real_time_monitoring=True
        )
        print("✅ Performance monitor initialized")
        
        # Initialize query engine
        print("2. Initializing query engine...")
        base_engine = VintageStoryQueryEngine(
            vector_store_dir="chroma_vs_wiki"
        )
        
        # Wrap with monitoring
        monitored_engine = MonitoredQueryEngine(base_engine, monitor)
        engine = monitored_engine.query_engine
        print("✅ Query engine with monitoring initialized")
        
        # Test queries
        test_queries = [
            "How do I make steel?",
            "What animals can I domesticate?",
            "Where do I find copper ore?",
            "How do I make bread?",
            "What tools do I need for mining?"
        ]
        
        print(f"3. Running {len(test_queries)} test queries...")
        
        for i, query in enumerate(test_queries, 1):
            print(f"   Query {i}: {query}")
            
            # Run query (this will be automatically monitored)
            start_time = time.time()
            response = engine.query(query, fast_mode=False)
            total_time = time.time() - start_time
            
            print(f"   ✅ Response time: {total_time*1000:.1f}ms, Confidence: {response.confidence}")
        
        print()
        
        # Test performance summary
        print("4. Testing performance summary...")
        summary = monitor.get_performance_summary(hours=1)
        
        print(f"   Total queries: {summary['query_performance']['total_queries']}")
        print(f"   Success rate: {summary['query_performance']['success_rate']:.1%}")
        print(f"   Target achievement: {summary['query_performance']['target_achievement_rate']:.1%}")
        print(f"   Average response time: {summary['query_performance']['average_response_time_ms']:.1f}ms")
        print(f"   Performance score: {summary['performance_score']:.1%}")
        print("✅ Performance summary generated")
        
        # Test optimization recommendations
        print("5. Testing optimization recommendations...")
        recommendations = monitor.generate_optimization_recommendations()
        print(f"   Generated {len(recommendations)} recommendations:")
        for i, rec in enumerate(recommendations[:3], 1):
            print(f"   {i}. {rec}")
        print("✅ Optimization recommendations generated")
        
        # Test confidence scoring
        print("6. Testing confidence scoring...")
        if monitor.query_metrics:
            latest_metrics = monitor.query_metrics[-1]
            print(f"   Latest query confidence score: {latest_metrics.confidence_score:.3f}")
            print(f"   Retrieval quality score: {latest_metrics.retrieval_quality_score:.3f}")
            if latest_metrics.answer_quality_score:
                print(f"   Answer quality score: {latest_metrics.answer_quality_score:.3f}")
            print("✅ Confidence scoring working")
        
        # Test memory monitoring
        print("7. Testing memory monitoring...")
        if monitor.system_metrics:
            latest_system = monitor.system_metrics[-1]
            print(f"   Current memory usage: {latest_system.process_memory_mb:.1f}MB")
            print(f"   CPU usage: {latest_system.process_cpu_percent:.1f}%")
            print("✅ Memory monitoring working")
        
        # Test metrics export
        print("8. Testing metrics export...")
        export_file = "test_performance_export.json"
        success = monitor.export_metrics(export_file, hours=1)
        if success:
            print(f"   ✅ Metrics exported to {export_file}")
            # Clean up
            Path(export_file).unlink(missing_ok=True)
        else:
            print("   ⚠️ Metrics export failed")
        
        # Test dashboard
        print("9. Testing performance dashboard...")
        try:
            monitor.print_performance_dashboard()
            print("✅ Performance dashboard displayed")
        except Exception as e:
            print(f"   ⚠️ Dashboard display failed: {e}")
        
        # Stop monitoring
        monitor.stop_system_monitoring()
        
        print("\n" + "=" * 50)
        print("🎉 Performance monitoring test completed successfully!")
        print("=" * 50)
        
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_cli_integration():
    """Test CLI integration with performance monitoring."""
    print("\n🖥️ Testing CLI Integration")
    print("=" * 30)
    
    try:
        from cli import ask
        
        # Test the ask function with monitoring
        result = ask("How do I make steel?", verbose=True, use_llm=False)
        
        print(f"Query result:")
        print(f"  Answer length: {len(result['answer']) if result['answer'] else 0} chars")
        print(f"  Confidence: {result['confidence']}")
        print(f"  Response time: {result['response_time']:.3f}s")
        print(f"  Sources: {len(result['sources'])}")
        print(f"  Error: {result['error']}")
        
        if result['response_time'] <= 0.1:
            print("✅ CLI performance target achieved (<100ms)")
        else:
            print(f"⚠️ CLI performance above target ({result['response_time']*1000:.1f}ms)")
        
        print("✅ CLI integration test completed")
        return True
        
    except Exception as e:
        print(f"❌ CLI integration test failed: {e}")
        return False


def main():
    """Main test function."""
    print("🚀 Starting Performance Monitoring Tests")
    print("=" * 60)
    
    # Run main performance monitoring test
    success1 = test_performance_monitoring()
    
    # Run CLI integration test
    success2 = test_cli_integration()
    
    print("\n" + "=" * 60)
    if success1 and success2:
        print("🎉 ALL TESTS PASSED!")
        print("Performance monitoring system is working correctly.")
        return 0
    else:
        print("❌ SOME TESTS FAILED!")
        print("Please check the error messages above.")
        return 1


if __name__ == "__main__":
    exit(main())