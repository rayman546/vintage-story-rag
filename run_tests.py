#!/usr/bin/env python3
"""
Test Runner for Vintage Story RAG System

This script orchestrates the complete test suite including:
- Unit tests for text processing, chunking, and embedding functions
- Integration tests for end-to-end query workflows  
- Performance benchmarks targeting sub-100ms response times
- Accuracy evaluation framework with 85% helpfulness target

Requirements covered: 8.1, 8.2, 8.3, 8.4, 8.5
"""

import sys
import time
import json
import subprocess
from pathlib import Path
from typing import Dict, List, Any, Optional
import argparse

# Import test modules
from test_suite import run_test_suite
from performance_benchmarks import PerformanceBenchmarkSuite
from accuracy_evaluation import AccuracyEvaluator


class TestRunner:
    """Orchestrates comprehensive testing of the RAG system."""
    
    def __init__(
        self,
        vector_store_dir: str = "chroma_vs_wiki",
        enable_llm: bool = False,
        lm_studio_url: str = "http://localhost:1234/v1",
        performance_target_ms: float = 100.0,
        accuracy_target: float = 0.85
    ):
        """
        Initialize test runner.
        
        Args:
            vector_store_dir: Directory containing vector store
            enable_llm: Whether to test LLM functionality
            lm_studio_url: LM Studio API URL
            performance_target_ms: Performance target in milliseconds
            accuracy_target: Accuracy target (0.85 = 85%)
        """
        self.vector_store_dir = Path(vector_store_dir)
        self.enable_llm = enable_llm
        self.lm_studio_url = lm_studio_url
        self.performance_target_ms = performance_target_ms
        self.accuracy_target = accuracy_target
        
        # Test results storage
        self.test_results = {}
        self.start_time = time.time()
    
    def check_prerequisites(self) -> bool:
        """Check if all prerequisites are met for testing."""
        print("🔍 Checking test prerequisites...")
        
        issues = []
        
        # Check vector store
        if not self.vector_store_dir.exists():
            issues.append(f"Vector store not found at {self.vector_store_dir}")
        else:
            print(f"✅ Vector store found at {self.vector_store_dir}")
        
        # Check Python dependencies
        required_packages = [
            "chromadb", "langchain", "sentence_transformers", 
            "fastapi", "openai", "beautifulsoup4", "tqdm", "loguru"
        ]
        
        missing_packages = []
        for package in required_packages:
            try:
                __import__(package.replace("-", "_"))
            except ImportError:
                missing_packages.append(package)
        
        if missing_packages:
            issues.append(f"Missing packages: {', '.join(missing_packages)}")
        else:
            print(f"✅ All required packages available")
        
        # Check LM Studio if enabled
        if self.enable_llm:
            try:
                import requests
                response = requests.get(f"{self.lm_studio_url}/models", timeout=5)
                if response.status_code == 200:
                    print(f"✅ LM Studio accessible at {self.lm_studio_url}")
                else:
                    issues.append(f"LM Studio not responding properly at {self.lm_studio_url}")
            except Exception as e:
                issues.append(f"Cannot connect to LM Studio: {e}")
        
        if issues:
            print("❌ Prerequisites check failed:")
            for issue in issues:
                print(f"  • {issue}")
            return False
        
        print("✅ All prerequisites met")
        return True
    
    def run_unit_tests(self) -> Dict[str, Any]:
        """Run unit tests for core components."""
        print("\n" + "="*60)
        print("🧪 Running Unit Tests")
        print("="*60)
        
        start_time = time.time()
        
        try:
            # Run the test suite
            success = run_test_suite()
            
            duration = time.time() - start_time
            
            result = {
                "test_type": "unit_tests",
                "success": success,
                "duration_seconds": duration,
                "timestamp": time.time()
            }
            
            if success:
                print(f"✅ Unit tests completed successfully in {duration:.1f}s")
            else:
                print(f"❌ Unit tests failed after {duration:.1f}s")
            
            return result
            
        except Exception as e:
            duration = time.time() - start_time
            print(f"❌ Unit tests crashed: {e}")
            
            return {
                "test_type": "unit_tests",
                "success": False,
                "duration_seconds": duration,
                "error": str(e),
                "timestamp": time.time()
            }
    
    def run_performance_tests(self) -> Dict[str, Any]:
        """Run performance benchmarks."""
        print("\n" + "="*60)
        print("⚡ Running Performance Tests")
        print("="*60)
        
        start_time = time.time()
        
        try:
            # Initialize benchmark suite
            benchmark_suite = PerformanceBenchmarkSuite(
                vector_store_dir=str(self.vector_store_dir),
                target_latency_ms=self.performance_target_ms,
                enable_llm=self.enable_llm,
                lm_studio_url=self.lm_studio_url
            )
            
            # Run comprehensive benchmarks
            results = benchmark_suite.run_comprehensive_benchmark()
            
            duration = time.time() - start_time
            
            # Determine success based on performance score
            overall_score = results.get("overall_score", 0.0)
            success = overall_score >= 0.7  # 70% threshold for success
            
            result = {
                "test_type": "performance_tests",
                "success": success,
                "duration_seconds": duration,
                "overall_score": overall_score,
                "target_latency_ms": self.performance_target_ms,
                "detailed_results": results,
                "timestamp": time.time()
            }
            
            if success:
                print(f"✅ Performance tests completed successfully in {duration:.1f}s")
                print(f"🚀 Overall performance score: {overall_score:.1%}")
            else:
                print(f"⚠️ Performance tests completed with issues in {duration:.1f}s")
                print(f"🐌 Overall performance score: {overall_score:.1%} (target: ≥70%)")
            
            return result
            
        except Exception as e:
            duration = time.time() - start_time
            print(f"❌ Performance tests crashed: {e}")
            
            return {
                "test_type": "performance_tests",
                "success": False,
                "duration_seconds": duration,
                "error": str(e),
                "timestamp": time.time()
            }
    
    def run_accuracy_tests(self) -> Dict[str, Any]:
        """Run accuracy evaluation."""
        print("\n" + "="*60)
        print("🎯 Running Accuracy Tests")
        print("="*60)
        
        start_time = time.time()
        
        try:
            # Initialize accuracy evaluator
            evaluator = AccuracyEvaluator(
                vector_store_dir=str(self.vector_store_dir),
                helpfulness_target=self.accuracy_target,
                enable_llm=self.enable_llm,
                lm_studio_url=self.lm_studio_url
            )
            
            # Run comprehensive accuracy evaluation
            report = evaluator.run_accuracy_evaluation()
            
            # Print results
            evaluator.print_accuracy_report(report)
            
            duration = time.time() - start_time
            
            result = {
                "test_type": "accuracy_tests",
                "success": report.target_achieved,
                "duration_seconds": duration,
                "helpfulness_rate": report.helpfulness_rate,
                "target_rate": self.accuracy_target,
                "average_score": report.average_score,
                "category_scores": report.category_scores,
                "detailed_report": report,
                "timestamp": time.time()
            }
            
            if report.target_achieved:
                print(f"✅ Accuracy tests completed successfully in {duration:.1f}s")
                print(f"🎯 Helpfulness rate: {report.helpfulness_rate:.1%} (target: {self.accuracy_target:.0%})")
            else:
                print(f"⚠️ Accuracy tests completed below target in {duration:.1f}s")
                print(f"🎯 Helpfulness rate: {report.helpfulness_rate:.1%} (target: {self.accuracy_target:.0%})")
            
            return result
            
        except Exception as e:
            duration = time.time() - start_time
            print(f"❌ Accuracy tests crashed: {e}")
            
            return {
                "test_type": "accuracy_tests",
                "success": False,
                "duration_seconds": duration,
                "error": str(e),
                "timestamp": time.time()
            }
    
    def run_integration_tests(self) -> Dict[str, Any]:
        """Run integration tests for end-to-end workflows."""
        print("\n" + "="*60)
        print("🔗 Running Integration Tests")
        print("="*60)
        
        start_time = time.time()
        
        try:
            from query_engine import VintageStoryQueryEngine
            from cli import ask
            
            # Initialize query engine
            query_engine = VintageStoryQueryEngine(
                vector_store_dir=str(self.vector_store_dir),
                lm_studio_base_url=self.lm_studio_url
            )
            
            # Test queries for integration testing
            test_queries = [
                "How do I make steel?",
                "What animals can I domesticate?",
                "Where do I find copper ore?"
            ]
            
            successful_tests = 0
            total_tests = len(test_queries)
            test_details = []
            
            for query in test_queries:
                print(f"Testing query: {query}")
                
                try:
                    # Test retrieval workflow
                    response = query_engine.query(query)
                    retrieval_success = len(response.results) > 0
                    
                    # Test CLI workflow
                    cli_result = ask(query, use_llm=False)
                    cli_success = cli_result["error"] is None
                    
                    # Test LLM workflow if enabled
                    llm_success = True
                    if self.enable_llm:
                        try:
                            llm_response = query_engine.query_with_llm(query)
                            llm_success = llm_response.error is None
                        except Exception:
                            llm_success = False
                    
                    overall_success = retrieval_success and cli_success and llm_success
                    
                    if overall_success:
                        successful_tests += 1
                        print(f"  ✅ All workflows successful")
                    else:
                        print(f"  ❌ Some workflows failed")
                        print(f"    Retrieval: {'✅' if retrieval_success else '❌'}")
                        print(f"    CLI: {'✅' if cli_success else '❌'}")
                        print(f"    LLM: {'✅' if llm_success else '❌'}")
                    
                    test_details.append({
                        "query": query,
                        "retrieval_success": retrieval_success,
                        "cli_success": cli_success,
                        "llm_success": llm_success,
                        "overall_success": overall_success
                    })
                    
                except Exception as e:
                    print(f"  ❌ Test failed: {e}")
                    test_details.append({
                        "query": query,
                        "error": str(e),
                        "overall_success": False
                    })
            
            duration = time.time() - start_time
            success_rate = successful_tests / total_tests
            success = success_rate >= 0.8  # 80% success rate required
            
            result = {
                "test_type": "integration_tests",
                "success": success,
                "duration_seconds": duration,
                "successful_tests": successful_tests,
                "total_tests": total_tests,
                "success_rate": success_rate,
                "test_details": test_details,
                "timestamp": time.time()
            }
            
            if success:
                print(f"✅ Integration tests completed successfully in {duration:.1f}s")
                print(f"🔗 Success rate: {success_rate:.1%}")
            else:
                print(f"⚠️ Integration tests completed with issues in {duration:.1f}s")
                print(f"🔗 Success rate: {success_rate:.1%} (target: ≥80%)")
            
            return result
            
        except Exception as e:
            duration = time.time() - start_time
            print(f"❌ Integration tests crashed: {e}")
            
            return {
                "test_type": "integration_tests",
                "success": False,
                "duration_seconds": duration,
                "error": str(e),
                "timestamp": time.time()
            }
    
    def generate_test_report(self) -> Dict[str, Any]:
        """Generate comprehensive test report."""
        total_duration = time.time() - self.start_time
        
        # Calculate overall success
        test_successes = [result.get("success", False) for result in self.test_results.values()]
        overall_success = all(test_successes) if test_successes else False
        success_rate = sum(test_successes) / len(test_successes) if test_successes else 0.0
        
        # Generate summary
        summary = {
            "overall_success": overall_success,
            "success_rate": success_rate,
            "total_duration_seconds": total_duration,
            "tests_run": len(self.test_results),
            "successful_tests": sum(test_successes),
            "failed_tests": len(test_successes) - sum(test_successes),
            "timestamp": time.time()
        }
        
        # Compile detailed results
        report = {
            "summary": summary,
            "configuration": {
                "vector_store_dir": str(self.vector_store_dir),
                "enable_llm": self.enable_llm,
                "lm_studio_url": self.lm_studio_url,
                "performance_target_ms": self.performance_target_ms,
                "accuracy_target": self.accuracy_target
            },
            "detailed_results": self.test_results
        }
        
        return report
    
    def print_final_report(self, report: Dict[str, Any]):
        """Print final test report."""
        print("\n" + "="*60)
        print("📋 FINAL TEST REPORT")
        print("="*60)
        
        summary = report["summary"]
        
        print(f"🏁 Overall Result: {'✅ SUCCESS' if summary['overall_success'] else '❌ FAILURE'}")
        print(f"📊 Success Rate: {summary['success_rate']:.1%}")
        print(f"⏱️ Total Duration: {summary['total_duration_seconds']:.1f}s")
        print(f"🧪 Tests Run: {summary['tests_run']}")
        print(f"✅ Successful: {summary['successful_tests']}")
        print(f"❌ Failed: {summary['failed_tests']}")
        print()
        
        print("📈 Test Breakdown:")
        for test_type, result in self.test_results.items():
            status = "✅" if result.get("success", False) else "❌"
            duration = result.get("duration_seconds", 0)
            print(f"  {status} {test_type.replace('_', ' ').title()}: {duration:.1f}s")
            
            # Show specific metrics
            if test_type == "performance_tests" and "overall_score" in result:
                print(f"    Performance Score: {result['overall_score']:.1%}")
            elif test_type == "accuracy_tests" and "helpfulness_rate" in result:
                print(f"    Helpfulness Rate: {result['helpfulness_rate']:.1%}")
            elif test_type == "integration_tests" and "success_rate" in result:
                print(f"    Integration Success: {result['success_rate']:.1%}")
        
        print()
        
        # Overall assessment
        if summary['overall_success']:
            print("🚀 System Status: All tests passed - system ready for production")
        elif summary['success_rate'] >= 0.75:
            print("⚠️ System Status: Most tests passed - minor issues to address")
        elif summary['success_rate'] >= 0.5:
            print("🔧 System Status: Some tests failed - significant issues to address")
        else:
            print("🚨 System Status: Major test failures - system needs significant work")
        
        # Recommendations
        print("\n💡 Recommendations:")
        if not summary['overall_success']:
            failed_tests = [name for name, result in self.test_results.items() if not result.get("success", False)]
            print(f"  • Address failures in: {', '.join(failed_tests)}")
        
        if "performance_tests" in self.test_results:
            perf_result = self.test_results["performance_tests"]
            if perf_result.get("overall_score", 0) < 0.8:
                print(f"  • Optimize performance - current score: {perf_result.get('overall_score', 0):.1%}")
        
        if "accuracy_tests" in self.test_results:
            acc_result = self.test_results["accuracy_tests"]
            if acc_result.get("helpfulness_rate", 0) < self.accuracy_target:
                print(f"  • Improve answer quality - current rate: {acc_result.get('helpfulness_rate', 0):.1%}")
    
    def save_report(self, report: Dict[str, Any], filename: str):
        """Save test report to JSON file."""
        with open(filename, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        print(f"💾 Test report saved to {filename}")
    
    def run_all_tests(self) -> bool:
        """Run all tests and return overall success."""
        print("🏁 Starting Comprehensive Test Suite for Vintage Story RAG System")
        print("="*60)
        print(f"🎯 Performance Target: <{self.performance_target_ms}ms")
        print(f"🎯 Accuracy Target: {self.accuracy_target:.0%}")
        print(f"🤖 LLM Testing: {'Enabled' if self.enable_llm else 'Disabled'}")
        print()
        
        # Check prerequisites
        if not self.check_prerequisites():
            print("❌ Prerequisites not met - aborting tests")
            return False
        
        # Run test suites
        test_suites = [
            ("unit_tests", self.run_unit_tests),
            ("integration_tests", self.run_integration_tests),
            ("performance_tests", self.run_performance_tests),
            ("accuracy_tests", self.run_accuracy_tests)
        ]
        
        for test_name, test_function in test_suites:
            try:
                result = test_function()
                self.test_results[test_name] = result
            except Exception as e:
                print(f"❌ {test_name} crashed: {e}")
                self.test_results[test_name] = {
                    "test_type": test_name,
                    "success": False,
                    "error": str(e),
                    "timestamp": time.time()
                }
        
        # Generate and print final report
        report = self.generate_test_report()
        self.print_final_report(report)
        
        # Save report
        timestamp = int(time.time())
        report_filename = f"test_report_{timestamp}.json"
        self.save_report(report, report_filename)
        
        return report["summary"]["overall_success"]


def main():
    """Main entry point for test runner."""
    parser = argparse.ArgumentParser(
        description="Run comprehensive test suite for Vintage Story RAG system",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Test Types:
  unit        - Unit tests for core components
  integration - End-to-end workflow tests
  performance - Performance benchmarks (<100ms target)
  accuracy    - Accuracy evaluation (85% helpfulness target)
  all         - Run all test suites (default)

Examples:
  python run_tests.py                    # Run all tests
  python run_tests.py --test-type unit   # Run only unit tests
  python run_tests.py --enable-llm       # Include LLM testing
        """
    )
    
    parser.add_argument(
        "--vector-store-dir", 
        default="chroma_vs_wiki",
        help="Directory containing vector store (default: chroma_vs_wiki)"
    )
    
    parser.add_argument(
        "--test-type",
        choices=["unit", "integration", "performance", "accuracy", "all"],
        default="all",
        help="Type of tests to run (default: all)"
    )
    
    parser.add_argument(
        "--enable-llm",
        action="store_true",
        help="Enable LLM testing (requires LM Studio)"
    )
    
    parser.add_argument(
        "--lm-studio-url",
        default="http://localhost:1234/v1",
        help="LM Studio API URL (default: http://localhost:1234/v1)"
    )
    
    parser.add_argument(
        "--performance-target",
        type=float,
        default=100.0,
        help="Performance target in milliseconds (default: 100.0)"
    )
    
    parser.add_argument(
        "--accuracy-target",
        type=float,
        default=0.85,
        help="Accuracy target as decimal (default: 0.85 = 85%%)"
    )
    
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run quick tests with reduced scope"
    )
    
    args = parser.parse_args()
    
    # Initialize test runner
    test_runner = TestRunner(
        vector_store_dir=args.vector_store_dir,
        enable_llm=args.enable_llm,
        lm_studio_url=args.lm_studio_url,
        performance_target_ms=args.performance_target,
        accuracy_target=args.accuracy_target
    )
    
    try:
        if args.test_type == "all":
            success = test_runner.run_all_tests()
        elif args.test_type == "unit":
            result = test_runner.run_unit_tests()
            success = result["success"]
        elif args.test_type == "integration":
            result = test_runner.run_integration_tests()
            success = result["success"]
        elif args.test_type == "performance":
            result = test_runner.run_performance_tests()
            success = result["success"]
        elif args.test_type == "accuracy":
            result = test_runner.run_accuracy_tests()
            success = result["success"]
        
        if success:
            print(f"\n🎉 Test suite completed successfully!")
            return 0
        else:
            print(f"\n⚠️ Test suite completed with failures")
            return 1
            
    except KeyboardInterrupt:
        print(f"\n👋 Test suite interrupted by user")
        return 130
    except Exception as e:
        print(f"\n❌ Test suite crashed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())