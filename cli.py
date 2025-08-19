#!/usr/bin/env python3
"""
Vintage Story RAG CLI Interface

Simple command-line interface for querying the Vintage Story wiki using RAG.
Supports both retrieval-only mode and full LLM generation with sub-100ms latency target.
Includes automation-friendly ask() function interface.
"""

import argparse
import sys
import time
import warnings
from pathlib import Path
from typing import Optional, Dict, Any

from query_engine import VintageStoryQueryEngine
from error_handling import get_error_handler, validate_query_input, run_health_check
from performance_monitor import PerformanceMonitor, MonitoredQueryEngine
from model_config import ModelConfiguration, ModelRegistry, ConfigurationLoader, ValidationResult
from loguru import logger

# Global engine instance for ask() function
_global_engine: Optional[VintageStoryQueryEngine] = None
_global_monitor: Optional[PerformanceMonitor] = None


def ask(query: str, verbose: bool = False, use_llm: bool = True, 
        fast_mode: bool = False,
        vector_store_dir: str = "chroma_vs_wiki",
        lm_studio_url: str = "http://localhost:1234/v1",
        model: str = "qwen3-4b-instruct",
        model_config: Optional[ModelConfiguration] = None) -> Dict[str, Any]:
    """
    Simple ask() function interface for automation and programmatic access.
    
    This function provides a clean, simple interface for other Python scripts
    to query the Vintage Story wiki without dealing with CLI argument parsing.
    
    Args:
        query: Natural language query about Vintage Story
        verbose: Whether to include detailed source information
        use_llm: Whether to generate natural language answer using LLM
        fast_mode: Skip reranking for sub-100ms performance (lower accuracy)
        vector_store_dir: Directory containing the vector store
        lm_studio_url: LM Studio API base URL
        model: Model name for LM Studio
        
    Returns:
        Dict containing:
        - answer: Generated answer (if use_llm=True) or formatted results
        - sources: List of source articles with metadata
        - confidence: Confidence level ("high", "medium", "low")
        - response_time: Total processing time in seconds
        - error: Error message if any issues occurred
        
    Example:
        >>> result = ask("How do I make steel?")
        >>> print(result['answer'])
        >>> print(f"Confidence: {result['confidence']}")
        >>> print(f"Response time: {result['response_time']:.3f}s")
    """
    global _global_engine
    
    try:
        # Validate input
        validated_query = validate_query_input(query)
        
        # Initialize engine if not already done (singleton pattern for performance)
        if _global_engine is None:
            vector_store_path = Path(vector_store_dir)
            if not vector_store_path.exists():
                return {
                    'answer': None,
                    'sources': [],
                    'confidence': 'low',
                    'response_time': 0.0,
                    'error': f"Vector store not found at {vector_store_path}. Run 'python ingest.py' first."
                }
            
            try:
                # Initialize performance monitor
                global _global_monitor
                _global_monitor = PerformanceMonitor(
                    target_latency_ms=100.0,
                    enable_real_time_monitoring=True
                )
                
                # Initialize query engine
                if model_config:
                    base_engine = VintageStoryQueryEngine(
                        vector_store_dir=vector_store_dir,
                        embedding_model_name=model_config.embedding_model,
                        reranker_model_name=model_config.reranker_model,
                        retrieval_k=model_config.retrieval_k,
                        rerank_k=model_config.rerank_k,
                        lm_studio_base_url=model_config.lm_studio_url,
                        lm_studio_model=model_config.lm_studio_model,
                        llm_temperature=model_config.llm_temperature,
                        llm_max_tokens=model_config.llm_max_tokens,
                        llm_top_p=model_config.llm_top_p
                    )
                else:
                    base_engine = VintageStoryQueryEngine(
                        vector_store_dir=vector_store_dir,
                        lm_studio_base_url=lm_studio_url,
                        lm_studio_model=model
                    )
                
                # Wrap with monitoring
                monitored_engine = MonitoredQueryEngine(base_engine, _global_monitor)
                _global_engine = monitored_engine.query_engine
                
            except Exception as e:
                return {
                    'answer': None,
                    'sources': [],
                    'confidence': 'low',
                    'response_time': 0.0,
                    'error': f"Failed to initialize query engine: {str(e)}"
                }
        
        start_time = time.time()
        
        # Note: fast_mode parameter is used as provided
        
        if use_llm:
            # Generate answer using LLM
            llm_response = _global_engine.query_with_llm(validated_query, fast_mode=fast_mode)
            total_time = time.time() - start_time
            
            # Check latency target
            if total_time > 0.1:  # 100ms target
                warnings.warn(f"Query exceeded 100ms latency target: {total_time:.3f}s", 
                            UserWarning)
            
            sources = []
            if verbose:
                sources = [
                    {
                        'title': source['title'],
                        'url': source.get('url', ''),
                        'relevance_score': source.get('relevance_score', 0.0)
                    }
                    for source in llm_response.sources
                ]
            
            return {
                'answer': llm_response.answer,
                'sources': sources,
                'confidence': llm_response.confidence,
                'response_time': total_time,
                'error': llm_response.error
            }
        
        else:
            # Retrieval-only mode
            response = _global_engine.query(validated_query, fast_mode=fast_mode)
            total_time = time.time() - start_time
            
            # Check latency target
            if total_time > 0.1:  # 100ms target
                warnings.warn(f"Query exceeded 100ms latency target: {total_time:.3f}s", 
                            UserWarning)
            
            # Format results as answer
            if response.results:
                answer_parts = [f"Found {len(response.results)} relevant results:\n"]
                for i, result in enumerate(response.results, 1):
                    answer_parts.append(f"{i}. {result.title}")
                    if verbose:
                        answer_parts.append(f"   Similarity: {result.similarity_score:.3f}")
                        if result.rerank_score is not None:
                            answer_parts.append(f"   Rerank Score: {result.rerank_score:.3f}")
                        answer_parts.append(f"   {result.text[:200]}...")
                    else:
                        answer_parts.append(f"   {result.text[:100]}...")
                    answer_parts.append("")
                
                answer = "\n".join(answer_parts)
            else:
                answer = "No relevant results found."
            
            sources = []
            if verbose:
                sources = [
                    {
                        'title': result.title,
                        'url': result.url,
                        'similarity_score': result.similarity_score,
                        'rerank_score': result.rerank_score
                    }
                    for result in response.results
                ]
            
            return {
                'answer': answer,
                'sources': sources,
                'confidence': response.confidence,
                'response_time': total_time,
                'error': None
            }
    
    except Exception as e:
        return {
            'answer': None,
            'sources': [],
            'confidence': 'low',
            'response_time': 0.0,
            'error': str(e)
        }


def list_available_models(model_type: Optional[str] = None) -> None:
    """
    Display available models with metadata.
    
    Args:
        model_type: Optional filter by model type ("embedding", "reranker", "generation")
    """
    registry = ModelRegistry()
    
    print("📋 Available Models")
    print("=" * 50)
    
    model_types = [model_type] if model_type else ["embedding", "reranker", "generation"]
    
    for mtype in model_types:
        models = registry.get_models_by_type(mtype)
        if not models:
            continue
            
        print(f"\n🔧 {mtype.title()} Models:")
        print("-" * 30)
        
        for name, info in models.items():
            # Status indicators
            size_icon = {"small": "🟢", "medium": "🟡", "large": "🔴"}.get(info.size.value, "⚪")
            speed_icon = {"fast": "⚡", "medium": "🚀", "slow": "🐌"}.get(info.speed.value, "❓")
            
            print(f"\n  {size_icon} {speed_icon} {name}")
            print(f"    Size: {info.size.value.title()} ({info.memory_mb}MB)")
            print(f"    Speed: {info.speed.value.title()}")
            
            if info.dimensions:
                print(f"    Dimensions: {info.dimensions}")
            if info.max_sequence_length:
                print(f"    Max Length: {info.max_sequence_length} tokens")
            if info.avg_latency_ms:
                print(f"    Avg Latency: {info.avg_latency_ms:.1f}ms")
            
            if info.description:
                print(f"    Description: {info.description}")
            
            if info.recommended_use_cases:
                print(f"    Use Cases: {', '.join(info.recommended_use_cases[:2])}")
            
            if info.performance_notes:
                print(f"    Notes: {info.performance_notes[0]}")
    
    print(f"\n💡 Legend:")
    print(f"  🟢 Small   🟡 Medium   🔴 Large   (Memory usage)")
    print(f"  ⚡ Fast    🚀 Medium   🐌 Slow    (Processing speed)")
    print(f"\n📖 Use --embedding-model, --reranker-model, or --model to specify models")


def run_benchmark(engine: VintageStoryQueryEngine, args) -> None:
    """
    Run performance benchmark with a set of test queries.
    
    Args:
        engine: Initialized query engine
        args: CLI arguments
    """
    # Standard test queries covering different topics
    test_queries = [
        "How do I make steel?",
        "What animals can I domesticate?",
        "How do I mine copper ore?",
        "What is the best way to preserve food?",
        "How do I make a blast furnace?",
        "What crops can I grow?",
        "How do I tame a wolf?",
        "What tools do I need for mining?",
        "How do I make bronze?",
        "What is the temperature system?"
    ]
    
    print(f"🏃 Running performance benchmark with {len(test_queries)} queries...")
    print(f"🎯 Target latency: <{args.latency_target*1000:.0f}ms")
    print()
    
    total_times = []
    successful_queries = 0
    queries_under_target = 0
    
    for i, query in enumerate(test_queries, 1):
        print(f"Query {i}/{len(test_queries)}: {query}")
        
        try:
            start_time = time.time()
            
            # Use fast mode for benchmark only if latency target is very aggressive (<50ms)
            fast_mode = args.latency_target <= 0.05
            
            if args.llm:
                response = engine.query_with_llm(query, fast_mode=fast_mode)
                success = response.error is None
            else:
                response = engine.query(query, fast_mode=fast_mode)
                success = len(response.results) > 0
            
            total_time = time.time() - start_time
            total_times.append(total_time)
            
            if success:
                successful_queries += 1
            
            if total_time <= args.latency_target:
                queries_under_target += 1
                status = "✅"
            else:
                status = "⚠️"
            
            print(f"  {status} {total_time:.3f}s ({'Success' if success else 'Failed'})")
            
        except Exception as e:
            print(f"  ❌ Error: {e}")
        
        print()
    
    # Calculate statistics
    if total_times:
        avg_time = sum(total_times) / len(total_times)
        min_time = min(total_times)
        max_time = max(total_times)
        
        print("📊 Benchmark Results:")
        print(f"  Total queries: {len(test_queries)}")
        print(f"  Successful: {successful_queries}/{len(test_queries)} ({successful_queries/len(test_queries)*100:.1f}%)")
        print(f"  Under target latency: {queries_under_target}/{len(test_queries)} ({queries_under_target/len(test_queries)*100:.1f}%)")
        print(f"  Average time: {avg_time:.3f}s")
        print(f"  Min time: {min_time:.3f}s")
        print(f"  Max time: {max_time:.3f}s")
        
        # Performance assessment
        if queries_under_target / len(test_queries) >= 0.9:
            print("🚀 Performance: Excellent (90%+ queries under target)")
        elif queries_under_target / len(test_queries) >= 0.7:
            print("✅ Performance: Good (70%+ queries under target)")
        elif queries_under_target / len(test_queries) >= 0.5:
            print("⚠️ Performance: Acceptable (50%+ queries under target)")
        else:
            print("🐌 Performance: Needs improvement (<50% queries under target)")


def main():
    """Main CLI entry point with enhanced performance monitoring."""
    parser = argparse.ArgumentParser(
        description="Query the Vintage Story wiki using RAG",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python cli.py "How do I make steel?"
  python cli.py "What animals can I domesticate?" --verbose
  python cli.py "How do I mine copper ore?" --llm
  python cli.py "How do I make steel?" --embedding-model all-mpnet-base-v2
  python cli.py "How do I make steel?" --reranker-model cross-encoder/ms-marco-MiniLM-L12-v2
  python cli.py "How do I make steel?" --config-file model_config.yaml
  python cli.py --list-models
        """
    )
    
    parser.add_argument(
        "query",
        nargs="?",
        help="Natural language query about Vintage Story (not required for --benchmark mode)"
    )
    
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show detailed results including sources and confidence scores"
    )
    
    parser.add_argument(
        "--llm",
        action="store_true",
        help="Generate natural language answer using local LLM (requires LM Studio)"
    )
    
    parser.add_argument(
        "--vector-store-dir",
        default="chroma_vs_wiki",
        help="Directory containing the vector store (default: chroma_vs_wiki)"
    )
    
    parser.add_argument(
        "--lm-studio-url",
        default="http://localhost:1234/v1",
        help="LM Studio API base URL (default: http://localhost:1234/v1)"
    )
    
    parser.add_argument(
        "--model",
        default="qwen3-4b-instruct",
        help="Model name for LM Studio (default: qwen3-4b-instruct)"
    )
    
    # Model configuration arguments
    parser.add_argument(
        "--embedding-model",
        help="Embedding model name (default: all-MiniLM-L6-v2)"
    )
    
    parser.add_argument(
        "--embedding-device",
        choices=["auto", "cpu", "cuda"],
        help="Device for embedding model (auto, cpu, cuda)"
    )
    
    parser.add_argument(
        "--embedding-backend",
        choices=["pytorch", "onnx", "openvino"],
        help="Backend for embedding model (pytorch, onnx, openvino)"
    )
    
    parser.add_argument(
        "--reranker-model",
        help="Reranking model name (default: cross-encoder/ms-marco-MiniLM-L6-v2)"
    )
    
    parser.add_argument(
        "--reranker-device",
        choices=["auto", "cpu", "cuda"],
        help="Device for reranking model (auto, cpu, cuda)"
    )
    
    parser.add_argument(
        "--reranker-backend",
        choices=["pytorch", "onnx", "openvino"],
        help="Backend for reranking model (pytorch, onnx, openvino)"
    )
    
    parser.add_argument(
        "--config-file",
        help="Path to YAML configuration file"
    )
    
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List available models with metadata and exit"
    )
    
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run performance benchmark with multiple queries"
    )
    
    parser.add_argument(
        "--latency-target",
        type=float,
        default=0.1,
        help="Latency target in seconds for performance warnings (default: 0.1)"
    )
    
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Suppress performance warnings and status messages"
    )
    
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Enable fast mode (skip reranking for sub-100ms performance)"
    )
    
    parser.add_argument(
        "--verify-offline",
        action="store_true",
        help="Run offline operation verification before processing queries"
    )
    
    parser.add_argument(
        "--enforce-offline",
        action="store_true",
        help="Enforce offline mode by blocking network access"
    )
    
    parser.add_argument(
        "--performance-dashboard",
        action="store_true",
        help="Show performance monitoring dashboard"
    )
    
    parser.add_argument(
        "--export-metrics",
        type=str,
        help="Export performance metrics to JSON file"
    )
    
    parser.add_argument(
        "--monitor-memory",
        action="store_true",
        help="Enable detailed memory usage monitoring"
    )
    
    args = parser.parse_args()
    
    # Handle --list-models command
    if args.list_models:
        list_available_models()
        return
    
    # Load model configuration from multiple sources
    try:
        config_loader = ConfigurationLoader()
        
        # Prepare CLI arguments for configuration
        cli_config = {}
        if args.embedding_model:
            cli_config['embedding_model'] = args.embedding_model
        if args.embedding_device:
            cli_config['embedding_device'] = args.embedding_device
        if args.embedding_backend:
            cli_config['embedding_backend'] = args.embedding_backend
        if args.reranker_model:
            cli_config['reranker_model'] = args.reranker_model
        if args.reranker_device:
            cli_config['reranker_device'] = args.reranker_device
        if args.reranker_backend:
            cli_config['reranker_backend'] = args.reranker_backend
        if hasattr(args, 'lm_studio_url'):
            cli_config['lm_studio_url'] = args.lm_studio_url
        if hasattr(args, 'model'):
            cli_config['lm_studio_model'] = args.model
        
        # Load configuration with CLI args taking precedence
        model_config = config_loader.load_configuration(
            cli_args=cli_config if cli_config else None,
            config_file_path=args.config_file
        )
        
        if not args.quiet:
            print(f"🔧 Model Configuration:")
            print(f"  Embedding: {model_config.embedding_model} ({model_config.embedding_backend.value})")
            print(f"  Reranker: {model_config.reranker_model} ({model_config.reranker_backend.value})")
            print(f"  Generation: {model_config.lm_studio_model} @ {model_config.lm_studio_url}")
            if model_config.config_source != "default":
                print(f"  Source: {model_config.config_source}")
            print()
        
    except Exception as e:
        print(f"❌ Configuration loading failed: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)
    
    # Run health check first
    if not args.quiet:
        print("🔍 Running system health check...")
    
    try:
        health_results = run_health_check(
            args.vector_store_dir,
            args.lm_studio_url,
            args.model
        )
        
        # Run offline verification if requested
        if args.verify_offline or args.enforce_offline:
            if not args.quiet:
                print("🔒 Running offline operation verification...")
            
            try:
                from offline_verification import run_offline_verification, OfflineMode
                
                offline_result = run_offline_verification(
                    vector_store_dir=args.vector_store_dir,
                    lm_studio_url=args.lm_studio_url,
                    lm_studio_model=args.model,
                    enforce_offline=args.enforce_offline,
                    strict_mode=True
                )
                
                if not args.quiet:
                    print(f"🔒 Offline Mode: {offline_result.offline_mode.value.upper()}")
                    print(f"🌐 Network Status: {offline_result.network_status.value.upper()}")
                
                if offline_result.offline_mode == OfflineMode.FAILED:
                    print("❌ Offline verification failed - cannot operate offline")
                    for error in offline_result.errors:
                        print(f"  • {error}")
                    sys.exit(1)
                elif offline_result.offline_mode == OfflineMode.DEGRADED:
                    print("⚠️ Offline operation degraded but functional")
                    if offline_result.warnings and not args.quiet:
                        for warning in offline_result.warnings:
                            print(f"  • {warning}")
                else:
                    print("✅ Offline operation verified")
                
                if offline_result.recommendations and not args.quiet:
                    print("💡 Recommendations:")
                    for rec in offline_result.recommendations:
                        print(f"  • {rec}")
                    print()
                        
            except ImportError:
                print("⚠️ Offline verification module not available")
            except Exception as e:
                print(f"⚠️ Offline verification failed: {e}")
                if args.enforce_offline:
                    sys.exit(1)
        
        if not args.quiet:
            overall_status = health_results['overall_status']
            if overall_status == 'healthy':
                print("✅ All systems healthy")
            elif overall_status == 'degraded':
                print("⚠️ Some systems degraded but functional")
            else:
                print("❌ System health issues detected")
                
            if health_results.get('recommendations'):
                print("💡 Recommendations:")
                for rec in health_results['recommendations']:
                    print(f"  • {rec}")
                print()
        
        # Check if vector store exists
        vector_store_path = Path(args.vector_store_dir)
        if not vector_store_path.exists():
            print(f"❌ Error: Vector store not found at {vector_store_path}")
            print("Please run 'python ingest.py' first to create the vector store.")
            sys.exit(1)
        
        # Initialize query engine with performance monitoring
        if not args.quiet:
            print("🔧 Initializing query engine with performance monitoring...")
        
        # Initialize performance monitor
        performance_monitor = PerformanceMonitor(
            target_latency_ms=args.latency_target * 1000,
            enable_real_time_monitoring=True
        )
        
        # Initialize base query engine with model configuration
        base_engine = VintageStoryQueryEngine(
            vector_store_dir=args.vector_store_dir,
            embedding_model_name=model_config.embedding_model,
            reranker_model_name=model_config.reranker_model,
            retrieval_k=model_config.retrieval_k,
            rerank_k=model_config.rerank_k,
            lm_studio_base_url=model_config.lm_studio_url,
            lm_studio_model=model_config.lm_studio_model,
            llm_temperature=model_config.llm_temperature,
            llm_max_tokens=model_config.llm_max_tokens,
            llm_top_p=model_config.llm_top_p
        )
        
        # Wrap with monitoring
        monitored_engine = MonitoredQueryEngine(base_engine, performance_monitor)
        engine = monitored_engine.query_engine
        
    except Exception as e:
        print(f"❌ Initialization failed: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)
    
    # Handle performance dashboard mode
    if args.performance_dashboard:
        performance_monitor.print_performance_dashboard()
        return
    
    # Handle metrics export
    if args.export_metrics:
        success = performance_monitor.export_metrics(args.export_metrics, hours=24)
        if success:
            print(f"✅ Metrics exported successfully")
        else:
            print(f"❌ Failed to export metrics")
        return
        
    # Handle benchmark mode
    if args.benchmark:
        run_benchmark(engine, args)
        
        # Show performance summary after benchmark
        if not args.quiet:
            print("\n" + "="*50)
            print("📊 Performance Monitoring Summary")
            print("="*50)
            summary = performance_monitor.get_performance_summary(hours=1)
            
            qp = summary["query_performance"]
            print(f"Target Achievement Rate: {qp['target_achievement_rate']:.1%}")
            print(f"Average Response Time: {qp['average_response_time_ms']:.1f}ms")
            print(f"Success Rate: {qp['success_rate']:.1%}")
            
            # Show optimization recommendations
            recommendations = performance_monitor.generate_optimization_recommendations()
            if recommendations:
                print("\n💡 Optimization Recommendations:")
                for i, rec in enumerate(recommendations[:3], 1):
                    print(f"  {i}. {rec}")
        
        return
        
    # Check if query is provided for non-benchmark mode
    if not args.query:
        print("❌ Error: Query is required when not using --benchmark mode")
        print("Use --help for usage information")
        sys.exit(1)
    
    try:
        # Only enable fast mode if explicitly requested or latency target is very aggressive (<50ms)
        fast_mode = args.fast or (args.latency_target <= 0.05)
        
        if not args.quiet:
            print(f"🔍 Query: {args.query}")
            if fast_mode:
                print("⚡ Fast mode enabled (skipping reranking for sub-100ms performance)")
            print()
        
        if args.llm:
            # Generate answer using LLM
            start_time = time.time()
            llm_response = engine.query_with_llm(args.query, fast_mode=fast_mode)
            total_time = time.time() - start_time
            
            # Check latency target
            if total_time > args.latency_target and not args.quiet:
                print(f"⚠️ Performance Warning: Query took {total_time:.3f}s (target: <{args.latency_target*1000:.0f}ms)")
            
            # Display answer
            print("📝 Answer:")
            print(llm_response.answer)
            print()
            
            # Show metadata with enhanced performance info
            print(f"⚡ Response time: {total_time:.3f}s")
            print(f"🎯 Confidence: {llm_response.confidence}")
            print(f"🤖 Model: {llm_response.model_name}")
            print(f"🔧 Generation time: {llm_response.generation_time:.3f}s")
            
            # Performance status indicator
            if not args.quiet:
                if total_time <= args.latency_target * 0.5:
                    print(f"🚀 Performance: Excellent (<{args.latency_target*500:.0f}ms)")
                elif total_time <= args.latency_target:
                    print(f"✅ Performance: Good (<{args.latency_target*1000:.0f}ms)")
                elif total_time <= args.latency_target * 2:
                    print(f"⚠️ Performance: Acceptable (<{args.latency_target*2000:.0f}ms)")
                else:
                    print("🐌 Performance: Slow")
            
            if llm_response.error:
                print(f"⚠️ Warning: {llm_response.error}")
            
            # Show sources if verbose
            if args.verbose and llm_response.sources:
                print("\n📚 Sources:")
                for i, source in enumerate(llm_response.sources, 1):
                    relevance = source.get('relevance_score', 0)
                    print(f"  {i}. {source['title']} (relevance: {relevance:.3f})")
                    if source.get('url'):
                        print(f"     {source['url']}")
                
                print(f"\n--- Context Used ---")
                print(llm_response.context_used)
        
        else:
            # Retrieval-only mode
            start_time = time.time()
            response = engine.query(args.query, fast_mode=fast_mode)
            total_time = time.time() - start_time
            
            # Check latency target
            if total_time > args.latency_target and not args.quiet:
                print(f"⚠️ Performance Warning: Query took {total_time:.3f}s (target: <{args.latency_target*1000:.0f}ms)")
            
            print(f"📄 Found {len(response.results)} relevant results:")
            print()
            
            # Display results
            for i, result in enumerate(response.results, 1):
                print(f"--- Result {i}: {result.title} ---")
                
                if args.verbose:
                    print(f"Similarity: {result.similarity_score:.3f}")
                    if result.rerank_score is not None:
                        print(f"Rerank Score: {result.rerank_score:.3f}")
                    print(f"URL: {result.url}")
                    print(f"Text: {result.text}")
                else:
                    # Show truncated text
                    text_preview = result.text[:200]
                    if len(result.text) > 200:
                        text_preview += "..."
                    print(text_preview)
                
                print()
            
            # Show summary with enhanced performance info
            print(f"⚡ Processing time: {total_time:.3f}s")
            print(f"🎯 Confidence: {response.confidence}")
            
            # Performance status indicator
            if not args.quiet:
                if total_time <= args.latency_target * 0.5:
                    print(f"🚀 Performance: Excellent (<{args.latency_target*500:.0f}ms)")
                elif total_time <= args.latency_target:
                    print(f"✅ Performance: Good (<{args.latency_target*1000:.0f}ms)")
                elif total_time <= args.latency_target * 2:
                    print(f"⚠️ Performance: Acceptable (<{args.latency_target*2000:.0f}ms)")
                else:
                    print("🐌 Performance: Slow")
            
            if args.verbose:
                print(f"📈 Expanded query: {response.expanded_query}")
                print(f"🔍 Retrieval time: {response.retrieval_time:.3f}s")
                print(f"🎯 Reranking time: {response.rerank_time:.3f}s")
                
                # Detailed performance breakdown
                print(f"\n--- Performance Breakdown ---")
                print(f"Query expansion: <1ms")
                print(f"Vector retrieval: {response.retrieval_time:.3f}s")
                print(f"Reranking: {response.rerank_time:.3f}s")
                print(f"Result formatting: {(total_time - response.retrieval_time - response.rerank_time):.3f}s")
    
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")
        sys.exit(0)
    
    except Exception as e:
        print(f"❌ Error: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()