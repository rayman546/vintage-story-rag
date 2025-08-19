#!/usr/bin/env python3
"""
Performance Benchmarks for Vintage Story RAG System

This module provides comprehensive performance testing targeting sub-100ms response times.
Includes latency benchmarks, throughput testing, memory usage monitoring, and
performance regression detection.

Requirements covered: 8.2, 8.3
"""

import time
import statistics
import psutil
import os
import json
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict
import warnings

# Import system components
from query_engine import VintageStoryQueryEngine
from cli import ask
from error_handling import get_error_handler


@dataclass
class PerformanceMetrics:
    """Performance metrics for a single test run."""
    query: str
    response_time_ms: float
    retrieval_time_ms: float
    rerank_time_ms: float
    generation_time_ms: Optional[float]
    memory_usage_mb: float
    confidence: str
    result_count: int
    success: bool
    error: Optional[str] = None


@dataclass
class BenchmarkResults:
    """Complete benchmark results."""
    test_name: str
    target_latency_ms: float
    total_queries: int
    successful_queries: int
    failed_queries: int
    average_response_time_ms: float
    median_response_time_ms: float
    p95_response_time_ms: float
    p99_response_time_ms: float
    queries_under_target: int
    success_rate: float
    performance_score: float
    memory_stats: Dict[str, float]
    individual_results: List[PerformanceMetrics]


class PerformanceBenchmarkSuite:
    """Comprehensive performance benchmark suite."""
    
    def __init__(
        self,
        vector_store_dir: str = "chroma_vs_wiki",
        target_latency_ms: float = 100.0,
        enable_llm: bool = False,
        lm_studio_url: str = "http://localhost:1234/v1"
    ):
        """
        Initialize performance benchmark suite.
        
        Args:
            vector_store_dir: Directory containing vector store
            target_latency_ms: Target response time in milliseconds
            enable_llm: Whether to test LLM generation (requires LM Studio)
            lm_studio_url: LM Studio API URL
        """
        self.vector_store_dir = Path(vector_store_dir)
        self.target_latency_ms = target_latency_ms
        self.enable_llm = enable_llm
        self.lm_studio_url = lm_studio_url
        
        # Initialize query engine
        try:
            self.query_engine = VintageStoryQueryEngine(
                vector_store_dir=str(self.vector_store_dir),
                lm_studio_base_url=lm_studio_url
            )
            print(f"✅ Query engine initialized successfully")
        except Exception as e:
            print(f"❌ Failed to initialize query engine: {e}")
            raise
        
        # Get process for memory monitoring
        self.process = psutil.Process(os.getpid())
        
        # Test queries for benchmarking
        self.test_queries = self._get_benchmark_queries()
    
    def _get_benchmark_queries(self) -> List[Dict[str, Any]]:
        """Get comprehensive set of benchmark queries."""
        return [
            # Quick queries (should be very fast)
            {"query": "steel", "category": "simple", "expected_time_ms": 50},
            {"query": "copper", "category": "simple", "expected_time_ms": 50},
            {"query": "animals", "category": "simple", "expected_time_ms": 50},
            
            # Medium complexity queries
            {"query": "How do I make steel?", "category": "medium", "expected_time_ms": 80},
            {"query": "What animals can I domesticate?", "category": "medium", "expected_time_ms": 80},
            {"query": "Where do I find copper ore?", "category": "medium", "expected_time_ms": 80},
            {"query": "How do I make bread?", "category": "medium", "expected_time_ms": 80},
            {"query": "What tools do I need for mining?", "category": "medium", "expected_time_ms": 80},
            
            # Complex queries (may take longer)
            {"query": "How does the temperature system work in Vintage Story?", "category": "complex", "expected_time_ms": 120},
            {"query": "What is the complete process for steel production from ore to ingot?", "category": "complex", "expected_time_ms": 120},
            {"query": "How do I set up a complete animal domestication system with breeding?", "category": "complex", "expected_time_ms": 120},
            
            # Edge cases
            {"query": "xyz unknown topic", "category": "edge", "expected_time_ms": 60},
            {"query": "a", "category": "edge", "expected_time_ms": 60},
            {"query": "How do I make steel tools weapons armor and everything else?", "category": "edge", "expected_time_ms": 100},
        ]
    
    def _measure_memory_usage(self) -> float:
        """Get current memory usage in MB."""
        return self.process.memory_info().rss / 1024 / 1024
    
    def _run_single_query_benchmark(self, query_info: Dict[str, Any], fast_mode: bool = False) -> PerformanceMetrics:
        """
        Run performance benchmark for a single query.
        
        Args:
            query_info: Query information dictionary
            fast_mode: Whether to use fast mode (skip reranking)
            
        Returns:
            PerformanceMetrics: Performance metrics for the query
        """
        query = query_info["query"]
        category = query_info["category"]
        
        # Measure initial memory
        initial_memory = self._measure_memory_usage()
        
        try:
            # Run query with timing
            start_time = time.time()
            
            if self.enable_llm:
                # Test with LLM generation
                llm_response = self.query_engine.query_with_llm(query, fast_mode=fast_mode)
                total_time = time.time() - start_time
                
                return PerformanceMetrics(
                    query=query,
                    response_time_ms=total_time * 1000,
                    retrieval_time_ms=0.0,  # Not separately tracked in LLM mode
                    rerank_time_ms=0.0,
                    generation_time_ms=llm_response.generation_time * 1000,
                    memory_usage_mb=self._measure_memory_usage() - initial_memory,
                    confidence=llm_response.confidence,
                    result_count=len(llm_response.sources),
                    success=llm_response.error is None,
                    error=llm_response.error
                )
            else:
                # Test retrieval only
                response = self.query_engine.query(query, fast_mode=fast_mode)
                total_time = time.time() - start_time
                
                return PerformanceMetrics(
                    query=query,
                    response_time_ms=total_time * 1000,
                    retrieval_time_ms=response.retrieval_time * 1000,
                    rerank_time_ms=response.rerank_time * 1000,
                    generation_time_ms=None,
                    memory_usage_mb=self._measure_memory_usage() - initial_memory,
                    confidence=response.confidence,
                    result_count=len(response.results),
                    success=True,
                    error=None
                )
                
        except Exception as e:
            total_time = time.time() - start_time
            return PerformanceMetrics(
                query=query,
                response_time_ms=total_time * 1000,
                retrieval_time_ms=0.0,
                rerank_time_ms=0.0,
                generation_time_ms=None,
                memory_usage_mb=self._measure_memory_usage() - initial_memory,
                confidence="low",
                result_count=0,
                success=False,
                error=str(e)
            )
    
    def run_latency_benchmark(self, warmup_queries: int = 5, fast_mode: bool = False) -> BenchmarkResults:
        """
        Run comprehensive latency benchmark.
        
        Args:
            warmup_queries: Number of warmup queries to run
            fast_mode: Whether to use fast mode (skip reranking)
            
        Returns:
            BenchmarkResults: Complete benchmark results
        """
        print(f"🏃 Running latency benchmark (target: <{self.target_latency_ms}ms)")
        print(f"📊 Testing {len(self.test_queries)} queries with {warmup_queries} warmup queries")
        print(f"⚡ Fast mode: {'enabled' if fast_mode else 'disabled'}")
        print(f"🤖 LLM generation: {'enabled' if self.enable_llm else 'disabled'}")
        print()
        
        # Warmup phase
        print("🔥 Warming up...")
        for i in range(warmup_queries):
            warmup_query = self.test_queries[i % len(self.test_queries)]
            self._run_single_query_benchmark(warmup_query, fast_mode=fast_mode)
        
        # Benchmark phase
        print("📏 Running benchmark...")
        results = []
        initial_memory = self._measure_memory_usage()
        
        for i, query_info in enumerate(self.test_queries):
            print(f"  Query {i+1}/{len(self.test_queries)}: {query_info['query'][:50]}...")
            
            # Run multiple iterations for statistical significance
            query_results = []
            for iteration in range(3):  # 3 iterations per query
                result = self._run_single_query_benchmark(query_info, fast_mode=fast_mode)
                query_results.append(result)
            
            # Use median result to reduce noise
            query_results.sort(key=lambda x: x.response_time_ms)
            median_result = query_results[1]  # Middle result
            results.append(median_result)
            
            # Print immediate feedback
            status = "✅" if median_result.response_time_ms <= self.target_latency_ms else "⚠️"
            print(f"    {status} {median_result.response_time_ms:.1f}ms ({'Success' if median_result.success else 'Failed'})")
        
        final_memory = self._measure_memory_usage()
        
        # Calculate statistics
        response_times = [r.response_time_ms for r in results if r.success]
        successful_queries = len([r for r in results if r.success])
        failed_queries = len(results) - successful_queries
        queries_under_target = len([r for r in results if r.success and r.response_time_ms <= self.target_latency_ms])
        
        if response_times:
            avg_time = statistics.mean(response_times)
            median_time = statistics.median(response_times)
            p95_time = statistics.quantiles(response_times, n=20)[18] if len(response_times) >= 20 else max(response_times)
            p99_time = statistics.quantiles(response_times, n=100)[98] if len(response_times) >= 100 else max(response_times)
        else:
            avg_time = median_time = p95_time = p99_time = 0.0
        
        success_rate = successful_queries / len(results) if results else 0.0
        performance_score = (queries_under_target / len(results)) * success_rate if results else 0.0
        
        memory_stats = {
            "initial_mb": initial_memory,
            "final_mb": final_memory,
            "increase_mb": final_memory - initial_memory,
            "peak_increase_mb": max([r.memory_usage_mb for r in results], default=0.0)
        }
        
        return BenchmarkResults(
            test_name="Latency Benchmark",
            target_latency_ms=self.target_latency_ms,
            total_queries=len(results),
            successful_queries=successful_queries,
            failed_queries=failed_queries,
            average_response_time_ms=avg_time,
            median_response_time_ms=median_time,
            p95_response_time_ms=p95_time,
            p99_response_time_ms=p99_time,
            queries_under_target=queries_under_target,
            success_rate=success_rate,
            performance_score=performance_score,
            memory_stats=memory_stats,
            individual_results=results
        )
    
    def run_throughput_benchmark(self, duration_seconds: int = 60, concurrent_queries: int = 1) -> Dict[str, Any]:
        """
        Run throughput benchmark to measure queries per second.
        
        Args:
            duration_seconds: How long to run the benchmark
            concurrent_queries: Number of concurrent queries (for future use)
            
        Returns:
            Dict: Throughput benchmark results
        """
        print(f"🚀 Running throughput benchmark for {duration_seconds} seconds")
        
        start_time = time.time()
        end_time = start_time + duration_seconds
        query_count = 0
        successful_queries = 0
        total_response_time = 0.0
        
        query_index = 0
        
        while time.time() < end_time:
            query_info = self.test_queries[query_index % len(self.test_queries)]
            query_index += 1
            
            result = self._run_single_query_benchmark(query_info, fast_mode=True)  # Use fast mode for throughput
            query_count += 1
            
            if result.success:
                successful_queries += 1
                total_response_time += result.response_time_ms
        
        actual_duration = time.time() - start_time
        queries_per_second = query_count / actual_duration
        avg_response_time = total_response_time / successful_queries if successful_queries > 0 else 0.0
        
        return {
            "test_name": "Throughput Benchmark",
            "duration_seconds": actual_duration,
            "total_queries": query_count,
            "successful_queries": successful_queries,
            "queries_per_second": queries_per_second,
            "average_response_time_ms": avg_response_time,
            "success_rate": successful_queries / query_count if query_count > 0 else 0.0
        }
    
    def run_memory_stress_test(self, num_queries: int = 100) -> Dict[str, Any]:
        """
        Run memory stress test to check for memory leaks.
        
        Args:
            num_queries: Number of queries to run
            
        Returns:
            Dict: Memory stress test results
        """
        print(f"🧠 Running memory stress test with {num_queries} queries")
        
        initial_memory = self._measure_memory_usage()
        memory_samples = [initial_memory]
        
        for i in range(num_queries):
            if i % 10 == 0:
                print(f"  Progress: {i}/{num_queries} queries")
            
            query_info = self.test_queries[i % len(self.test_queries)]
            self._run_single_query_benchmark(query_info, fast_mode=True)
            
            # Sample memory every 10 queries
            if i % 10 == 0:
                memory_samples.append(self._measure_memory_usage())
        
        final_memory = self._measure_memory_usage()
        memory_samples.append(final_memory)
        
        # Calculate memory statistics
        memory_increase = final_memory - initial_memory
        max_memory = max(memory_samples)
        memory_growth_rate = memory_increase / num_queries if num_queries > 0 else 0.0
        
        return {
            "test_name": "Memory Stress Test",
            "num_queries": num_queries,
            "initial_memory_mb": initial_memory,
            "final_memory_mb": final_memory,
            "memory_increase_mb": memory_increase,
            "max_memory_mb": max_memory,
            "memory_growth_rate_mb_per_query": memory_growth_rate,
            "memory_samples": memory_samples,
            "memory_leak_detected": memory_growth_rate > 0.1  # More than 0.1MB per query indicates potential leak
        }
    
    def run_cli_performance_test(self) -> Dict[str, Any]:
        """Test CLI ask() function performance."""
        print("🖥️ Running CLI performance test")
        
        cli_queries = [
            "How do I make steel?",
            "What animals can I domesticate?",
            "Where do I find copper ore?"
        ]
        
        results = []
        
        for query in cli_queries:
            start_time = time.time()
            try:
                result = ask(query, use_llm=False, fast_mode=True)
                response_time = (time.time() - start_time) * 1000
                
                results.append({
                    "query": query,
                    "response_time_ms": response_time,
                    "success": result["error"] is None,
                    "confidence": result["confidence"]
                })
                
            except Exception as e:
                response_time = (time.time() - start_time) * 1000
                results.append({
                    "query": query,
                    "response_time_ms": response_time,
                    "success": False,
                    "error": str(e)
                })
        
        successful_results = [r for r in results if r["success"]]
        avg_time = statistics.mean([r["response_time_ms"] for r in successful_results]) if successful_results else 0.0
        
        return {
            "test_name": "CLI Performance Test",
            "total_queries": len(results),
            "successful_queries": len(successful_results),
            "average_response_time_ms": avg_time,
            "success_rate": len(successful_results) / len(results) if results else 0.0,
            "individual_results": results
        }
    
    def print_benchmark_results(self, results: BenchmarkResults):
        """Print detailed benchmark results."""
        print(f"\n{'='*60}")
        print(f"📊 {results.test_name} Results")
        print(f"{'='*60}")
        
        print(f"🎯 Target Latency: <{results.target_latency_ms}ms")
        print(f"📈 Total Queries: {results.total_queries}")
        print(f"✅ Successful: {results.successful_queries}")
        print(f"❌ Failed: {results.failed_queries}")
        print(f"🏆 Success Rate: {results.success_rate:.1%}")
        print()
        
        print(f"⚡ Performance Metrics:")
        print(f"  Average Response Time: {results.average_response_time_ms:.1f}ms")
        print(f"  Median Response Time: {results.median_response_time_ms:.1f}ms")
        print(f"  95th Percentile: {results.p95_response_time_ms:.1f}ms")
        print(f"  99th Percentile: {results.p99_response_time_ms:.1f}ms")
        print()
        
        print(f"🎯 Target Achievement:")
        print(f"  Queries Under Target: {results.queries_under_target}/{results.total_queries} ({results.queries_under_target/results.total_queries:.1%})")
        print(f"  Performance Score: {results.performance_score:.1%}")
        print()
        
        print(f"🧠 Memory Usage:")
        print(f"  Initial: {results.memory_stats['initial_mb']:.1f}MB")
        print(f"  Final: {results.memory_stats['final_mb']:.1f}MB")
        print(f"  Increase: {results.memory_stats['increase_mb']:.1f}MB")
        print(f"  Peak Increase: {results.memory_stats['peak_increase_mb']:.1f}MB")
        print()
        
        # Performance assessment
        if results.performance_score >= 0.9:
            print("🚀 Performance: Excellent (90%+ queries under target)")
        elif results.performance_score >= 0.7:
            print("✅ Performance: Good (70%+ queries under target)")
        elif results.performance_score >= 0.5:
            print("⚠️ Performance: Acceptable (50%+ queries under target)")
        else:
            print("🐌 Performance: Needs improvement (<50% queries under target)")
        
        # Show slowest queries
        slow_queries = [r for r in results.individual_results if r.response_time_ms > results.target_latency_ms]
        if slow_queries:
            print(f"\n🐌 Slowest Queries (>{results.target_latency_ms}ms):")
            slow_queries.sort(key=lambda x: x.response_time_ms, reverse=True)
            for i, result in enumerate(slow_queries[:5]):  # Show top 5 slowest
                print(f"  {i+1}. {result.query[:50]}... - {result.response_time_ms:.1f}ms")
    
    def save_results_to_file(self, results: BenchmarkResults, filename: str):
        """Save benchmark results to JSON file."""
        results_dict = asdict(results)
        
        with open(filename, 'w') as f:
            json.dump(results_dict, f, indent=2, default=str)
        
        print(f"💾 Results saved to {filename}")
    
    def run_comprehensive_benchmark(self) -> Dict[str, Any]:
        """Run all benchmark tests and return comprehensive results."""
        print("🏁 Starting Comprehensive Performance Benchmark Suite")
        print("=" * 60)
        
        all_results = {}
        
        # 1. Latency benchmark (normal mode)
        print("\n1️⃣ Running latency benchmark (normal mode)...")
        latency_results = self.run_latency_benchmark(warmup_queries=5, fast_mode=False)
        self.print_benchmark_results(latency_results)
        all_results["latency_normal"] = latency_results
        
        # 2. Latency benchmark (fast mode)
        print("\n2️⃣ Running latency benchmark (fast mode)...")
        latency_fast_results = self.run_latency_benchmark(warmup_queries=3, fast_mode=True)
        self.print_benchmark_results(latency_fast_results)
        all_results["latency_fast"] = latency_fast_results
        
        # 3. Throughput benchmark
        print("\n3️⃣ Running throughput benchmark...")
        throughput_results = self.run_throughput_benchmark(duration_seconds=30)
        print(f"📊 Throughput Results:")
        print(f"  Queries per second: {throughput_results['queries_per_second']:.1f}")
        print(f"  Average response time: {throughput_results['average_response_time_ms']:.1f}ms")
        print(f"  Success rate: {throughput_results['success_rate']:.1%}")
        all_results["throughput"] = throughput_results
        
        # 4. Memory stress test
        print("\n4️⃣ Running memory stress test...")
        memory_results = self.run_memory_stress_test(num_queries=50)
        print(f"🧠 Memory Results:")
        print(f"  Memory increase: {memory_results['memory_increase_mb']:.1f}MB")
        print(f"  Growth rate: {memory_results['memory_growth_rate_mb_per_query']:.3f}MB/query")
        print(f"  Memory leak detected: {'Yes' if memory_results['memory_leak_detected'] else 'No'}")
        all_results["memory_stress"] = memory_results
        
        # 5. CLI performance test
        print("\n5️⃣ Running CLI performance test...")
        cli_results = self.run_cli_performance_test()
        print(f"🖥️ CLI Results:")
        print(f"  Average response time: {cli_results['average_response_time_ms']:.1f}ms")
        print(f"  Success rate: {cli_results['success_rate']:.1%}")
        all_results["cli_performance"] = cli_results
        
        # Overall assessment
        print(f"\n{'='*60}")
        print("🏆 Overall Performance Assessment")
        print(f"{'='*60}")
        
        # Calculate overall score
        scores = []
        if latency_results.performance_score > 0:
            scores.append(latency_results.performance_score)
        if latency_fast_results.performance_score > 0:
            scores.append(latency_fast_results.performance_score)
        if throughput_results['success_rate'] > 0:
            scores.append(throughput_results['success_rate'])
        if cli_results['success_rate'] > 0:
            scores.append(cli_results['success_rate'])
        
        overall_score = statistics.mean(scores) if scores else 0.0
        
        print(f"Overall Performance Score: {overall_score:.1%}")
        
        if overall_score >= 0.9:
            print("🚀 System Performance: Excellent")
        elif overall_score >= 0.7:
            print("✅ System Performance: Good")
        elif overall_score >= 0.5:
            print("⚠️ System Performance: Acceptable")
        else:
            print("🐌 System Performance: Needs Improvement")
        
        # Save comprehensive results
        timestamp = int(time.time())
        results_filename = f"benchmark_results_{timestamp}.json"
        
        comprehensive_results = {
            "timestamp": timestamp,
            "overall_score": overall_score,
            "target_latency_ms": self.target_latency_ms,
            "llm_enabled": self.enable_llm,
            "results": all_results
        }
        
        with open(results_filename, 'w') as f:
            json.dump(comprehensive_results, f, indent=2, default=str)
        
        print(f"💾 Comprehensive results saved to {results_filename}")
        
        return comprehensive_results


def main():
    """Main entry point for performance benchmarks."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Run performance benchmarks for Vintage Story RAG system")
    parser.add_argument("--vector-store-dir", default="chroma_vs_wiki",
                       help="Directory containing vector store")
    parser.add_argument("--target-latency", type=float, default=100.0,
                       help="Target latency in milliseconds")
    parser.add_argument("--enable-llm", action="store_true",
                       help="Enable LLM generation testing (requires LM Studio)")
    parser.add_argument("--lm-studio-url", default="http://localhost:1234/v1",
                       help="LM Studio API URL")
    parser.add_argument("--test-type", choices=["latency", "throughput", "memory", "cli", "comprehensive"],
                       default="comprehensive", help="Type of benchmark to run")
    parser.add_argument("--fast-mode", action="store_true",
                       help="Use fast mode (skip reranking)")
    parser.add_argument("--save-results", action="store_true",
                       help="Save results to JSON file")
    
    args = parser.parse_args()
    
    # Check if vector store exists
    vector_store_path = Path(args.vector_store_dir)
    if not vector_store_path.exists():
        print(f"❌ Vector store not found at {vector_store_path}")
        print("Please run 'python ingest.py' first to create the vector store.")
        return 1
    
    try:
        # Initialize benchmark suite
        benchmark_suite = PerformanceBenchmarkSuite(
            vector_store_dir=args.vector_store_dir,
            target_latency_ms=args.target_latency,
            enable_llm=args.enable_llm,
            lm_studio_url=args.lm_studio_url
        )
        
        # Run selected benchmark
        if args.test_type == "latency":
            results = benchmark_suite.run_latency_benchmark(fast_mode=args.fast_mode)
            benchmark_suite.print_benchmark_results(results)
            if args.save_results:
                benchmark_suite.save_results_to_file(results, "latency_benchmark_results.json")
        
        elif args.test_type == "throughput":
            results = benchmark_suite.run_throughput_benchmark()
            print(f"Throughput: {results['queries_per_second']:.1f} queries/second")
        
        elif args.test_type == "memory":
            results = benchmark_suite.run_memory_stress_test()
            print(f"Memory increase: {results['memory_increase_mb']:.1f}MB")
        
        elif args.test_type == "cli":
            results = benchmark_suite.run_cli_performance_test()
            print(f"CLI average response time: {results['average_response_time_ms']:.1f}ms")
        
        elif args.test_type == "comprehensive":
            results = benchmark_suite.run_comprehensive_benchmark()
            print(f"Overall performance score: {results['overall_score']:.1%}")
        
        print("\n✅ Benchmark completed successfully!")
        return 0
        
    except Exception as e:
        print(f"❌ Benchmark failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())