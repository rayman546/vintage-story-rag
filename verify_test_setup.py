#!/usr/bin/env python3
"""
Test Setup Verification Script

This script verifies that the test suite is properly configured and can run.
It performs basic checks and runs a minimal test to ensure everything is working.
"""

import sys
import os
import importlib
from pathlib import Path


def check_test_files():
    """Check that all test files exist."""
    required_files = [
        "test_suite.py",
        "performance_benchmarks.py", 
        "accuracy_evaluation.py",
        "run_tests.py",
        "pytest.ini"
    ]
    
    missing_files = []
    for file in required_files:
        if not Path(file).exists():
            missing_files.append(file)
    
    if missing_files:
        print(f"❌ Missing test files: {', '.join(missing_files)}")
        return False
    
    print("✅ All test files present")
    return True


def check_test_dependencies():
    """Check that test dependencies are available."""
    required_modules = [
        "unittest",
        "time", 
        "json",
        "pathlib",
        "statistics",
        "psutil",
        "dataclasses"
    ]
    
    missing_modules = []
    for module in required_modules:
        try:
            importlib.import_module(module)
        except ImportError:
            missing_modules.append(module)
    
    if missing_modules:
        print(f"❌ Missing test dependencies: {', '.join(missing_modules)}")
        return False
    
    print("✅ All test dependencies available")
    return True


def check_system_modules():
    """Check that system modules can be imported."""
    system_modules = [
        "download_wiki",
        "ingest", 
        "query_engine",
        "error_handling",
        "cli"
    ]
    
    missing_modules = []
    for module in system_modules:
        try:
            importlib.import_module(module)
        except ImportError as e:
            missing_modules.append(f"{module} ({e})")
    
    if missing_modules:
        print(f"❌ Cannot import system modules:")
        for module in missing_modules:
            print(f"  • {module}")
        return False
    
    print("✅ All system modules can be imported")
    return True


def run_basic_test():
    """Run a basic test to verify functionality."""
    try:
        # Import test modules
        from test_suite import TestVintageStoryRAGSystem
        from performance_benchmarks import PerformanceBenchmarkSuite
        from accuracy_evaluation import AccuracyEvaluator
        
        print("✅ Test modules imported successfully")
        
        # Test basic functionality
        from download_wiki import VintageStoryWikiProcessor
        processor = VintageStoryWikiProcessor(data_dir="test_verify")
        
        # Test text cleaning
        test_text = "'''Bold text''' with [[Link|display]]"
        cleaned = processor.clean_wiki_text(test_text)
        
        if "Bold text" in cleaned and "display" in cleaned:
            print("✅ Basic text processing works")
        else:
            print("❌ Basic text processing failed")
            return False
        
        # Clean up
        import shutil
        test_dir = Path("test_verify")
        if test_dir.exists():
            shutil.rmtree(test_dir)
        
        return True
        
    except Exception as e:
        print(f"❌ Basic test failed: {e}")
        return False


def check_vector_store():
    """Check if vector store exists for testing."""
    vector_store_dir = Path("chroma_vs_wiki")
    
    if vector_store_dir.exists():
        print("✅ Vector store found - full tests can run")
        return True
    else:
        print("⚠️ Vector store not found - some tests will be skipped")
        print("  Run 'make ingest' to create vector store for full testing")
        return False


def main():
    """Main verification function."""
    print("🔍 Verifying Test Suite Setup")
    print("=" * 40)
    
    checks = [
        ("Test Files", check_test_files),
        ("Test Dependencies", check_test_dependencies), 
        ("System Modules", check_system_modules),
        ("Basic Functionality", run_basic_test),
        ("Vector Store", check_vector_store)
    ]
    
    results = []
    for name, check_func in checks:
        print(f"\n{name}:")
        result = check_func()
        results.append(result)
    
    print("\n" + "=" * 40)
    print("📋 Verification Summary")
    print("=" * 40)
    
    passed = sum(results)
    total = len(results)
    
    for i, (name, _) in enumerate(checks):
        status = "✅" if results[i] else "❌"
        print(f"{status} {name}")
    
    print(f"\nOverall: {passed}/{total} checks passed")
    
    if passed == total:
        print("\n🎉 Test suite setup is complete and ready!")
        print("\nNext steps:")
        print("  • Run 'python run_tests.py --test-type unit' for unit tests")
        print("  • Run 'python run_tests.py --test-type all' for comprehensive tests")
        print("  • Run 'make test-all' for full test suite via Makefile")
        return 0
    elif passed >= total - 1:  # Allow vector store to be missing
        print("\n✅ Test suite setup is mostly complete!")
        print("\nRecommendations:")
        if not results[-1]:  # Vector store missing
            print("  • Run 'make ingest' to create vector store for full testing")
        print("  • Basic tests can run without vector store")
        return 0
    else:
        print("\n❌ Test suite setup has issues that need to be resolved")
        print("\nPlease fix the failed checks before running tests")
        return 1


if __name__ == "__main__":
    exit(main())