#!/usr/bin/env python3
"""
Vintage Story RAG System - Setup Verification and Service Status Checker

This module provides comprehensive verification of system setup, service status,
and health checks for the Vintage Story Wiki RAG system. It's used by both
the Makefile and Windows batch script to ensure consistent verification across platforms.
"""

import os
import sys
import json
import time
import subprocess
import platform
from pathlib import Path
from typing import Dict, List, Optional, Any
import requests
from loguru import logger

# Configure logger for verification output
logger.remove()  # Remove default handler
logger.add(sys.stdout, format="<level>{level}</level>: {message}", level="INFO")


class SystemVerifier:
    """Comprehensive system verification and health checking."""
    
    def __init__(
        self,
        venv_dir: str = "venv",
        wiki_data_dir: str = "wiki_data", 
        vector_store_dir: str = "chroma_vs_wiki",
        lm_studio_url: str = "http://localhost:1234/v1",
        lm_studio_model: str = "qwen/qwen3-4b-2507"
    ):
        self.venv_dir = Path(venv_dir)
        self.wiki_data_dir = Path(wiki_data_dir)
        self.vector_store_dir = Path(vector_store_dir)
        self.lm_studio_url = lm_studio_url
        self.lm_studio_model = lm_studio_model
        
        # Platform-specific paths
        if platform.system() == "Windows":
            self.python_exe = self.venv_dir / "Scripts" / "python.exe"
            self.pip_exe = self.venv_dir / "Scripts" / "pip.exe"
        else:
            self.python_exe = self.venv_dir / "bin" / "python"
            self.pip_exe = self.venv_dir / "bin" / "pip"
    
    def verify_python_environment(self) -> Dict[str, Any]:
        """Verify Python virtual environment setup."""
        result = {
            "status": "healthy",
            "details": {},
            "issues": []
        }
        
        # Check if virtual environment exists
        if not self.venv_dir.exists():
            result["status"] = "unhealthy"
            result["issues"].append("Virtual environment directory not found")
            return result
        
        # Check if Python executable exists
        if not self.python_exe.exists():
            result["status"] = "unhealthy"
            result["issues"].append("Python executable not found in virtual environment")
            return result
        
        try:
            # Get Python version
            version_result = subprocess.run(
                [str(self.python_exe), "--version"],
                capture_output=True,
                text=True,
                timeout=10
            )
            
            if version_result.returncode == 0:
                result["details"]["python_version"] = version_result.stdout.strip()
            else:
                result["status"] = "degraded"
                result["issues"].append("Failed to get Python version")
            
            # Check installed packages
            pip_result = subprocess.run(
                [str(self.pip_exe), "list", "--format=json"],
                capture_output=True,
                text=True,
                timeout=30
            )
            
            if pip_result.returncode == 0:
                packages = json.loads(pip_result.stdout)
                result["details"]["installed_packages"] = len(packages)
                
                # Check for key packages
                package_names = {pkg["name"].lower() for pkg in packages}
                required_packages = {
                    "chromadb", "langchain", "sentence-transformers", 
                    "fastapi", "uvicorn", "requests", "beautifulsoup4"
                }
                
                missing_packages = required_packages - package_names
                if missing_packages:
                    result["status"] = "degraded"
                    result["issues"].append(f"Missing packages: {', '.join(missing_packages)}")
                else:
                    result["details"]["required_packages"] = "all_present"
            else:
                result["status"] = "degraded"
                result["issues"].append("Failed to list installed packages")
                
        except subprocess.TimeoutExpired:
            result["status"] = "unhealthy"
            result["issues"].append("Python environment check timed out")
        except Exception as e:
            result["status"] = "unhealthy"
            result["issues"].append(f"Python environment check failed: {str(e)}")
        
        return result
    
    def verify_required_files(self) -> Dict[str, Any]:
        """Verify all required Python files are present."""
        result = {
            "status": "healthy",
            "details": {},
            "issues": []
        }
        
        required_files = [
            "requirements.txt",
            "download_wiki.py",
            "ingest.py", 
            "query_engine.py",
            "app.py",
            "cli.py",
            "error_handling.py"
        ]
        
        missing_files = []
        present_files = []
        
        for filename in required_files:
            file_path = Path(filename)
            if file_path.exists():
                present_files.append(filename)
                # Check if file is readable and not empty
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        content = f.read(100)  # Read first 100 chars
                        if not content.strip():
                            result["issues"].append(f"{filename} is empty")
                except Exception as e:
                    result["issues"].append(f"{filename} is not readable: {str(e)}")
            else:
                missing_files.append(filename)
        
        result["details"]["present_files"] = present_files
        result["details"]["missing_files"] = missing_files
        
        if missing_files:
            result["status"] = "unhealthy"
            result["issues"].append(f"Missing required files: {', '.join(missing_files)}")
        
        return result
    
    def verify_data_directories(self) -> Dict[str, Any]:
        """Verify data directories and their contents."""
        result = {
            "status": "healthy",
            "details": {},
            "issues": []
        }
        
        # Check wiki data
        wiki_jsonl = self.wiki_data_dir / "vs_wiki_articles.jsonl"
        if wiki_jsonl.exists():
            try:
                # Count lines in JSONL file
                with open(wiki_jsonl, 'r', encoding='utf-8') as f:
                    line_count = sum(1 for _ in f)
                result["details"]["wiki_articles"] = line_count
                
                if line_count == 0:
                    result["status"] = "degraded"
                    result["issues"].append("Wiki data file is empty")
                elif line_count < 100:
                    result["status"] = "degraded"
                    result["issues"].append(f"Wiki data seems incomplete ({line_count} articles)")
                
            except Exception as e:
                result["status"] = "degraded"
                result["issues"].append(f"Failed to read wiki data: {str(e)}")
        else:
            result["status"] = "degraded"
            result["issues"].append("Wiki data not found - run download step")
        
        # Check vector store
        if self.vector_store_dir.exists():
            try:
                # Check for ChromaDB files
                chroma_files = list(self.vector_store_dir.glob("**/*"))
                result["details"]["vector_store_files"] = len(chroma_files)
                
                if len(chroma_files) == 0:
                    result["status"] = "degraded"
                    result["issues"].append("Vector store directory is empty")
                
                # Check for ingestion marker
                ingestion_marker = self.vector_store_dir / ".ingested"
                if ingestion_marker.exists():
                    result["details"]["ingestion_completed"] = True
                else:
                    result["status"] = "degraded"
                    result["issues"].append("Vector store ingestion may be incomplete")
                    
            except Exception as e:
                result["status"] = "degraded"
                result["issues"].append(f"Failed to check vector store: {str(e)}")
        else:
            result["status"] = "degraded"
            result["issues"].append("Vector store not found - run ingest step")
        
        return result
    
    def verify_lm_studio_connection(self) -> Dict[str, Any]:
        """Verify LM Studio service availability."""
        result = {
            "status": "healthy",
            "details": {},
            "issues": []
        }
        
        try:
            # Test basic connectivity
            response = requests.get(
                f"{self.lm_studio_url.rstrip('/v1')}/health",
                timeout=5
            )
            
            if response.status_code == 200:
                result["details"]["connectivity"] = "healthy"
            else:
                result["status"] = "degraded"
                result["issues"].append(f"LM Studio health check returned {response.status_code}")
                
        except requests.exceptions.ConnectionError:
            result["status"] = "degraded"
            result["issues"].append("LM Studio not running or not accessible")
        except requests.exceptions.Timeout:
            result["status"] = "degraded"
            result["issues"].append("LM Studio connection timeout")
        except Exception as e:
            result["status"] = "degraded"
            result["issues"].append(f"LM Studio connection error: {str(e)}")
        
        # Test model availability
        try:
            models_response = requests.get(
                f"{self.lm_studio_url}/models",
                timeout=10
            )
            
            if models_response.status_code == 200:
                models_data = models_response.json()
                available_models = [model.get("id", "") for model in models_data.get("data", [])]
                result["details"]["available_models"] = available_models
                
                if self.lm_studio_model not in available_models:
                    result["status"] = "degraded"
                    result["issues"].append(f"Required model '{self.lm_studio_model}' not loaded")
                else:
                    result["details"]["required_model_loaded"] = True
                    
        except Exception as e:
            result["status"] = "degraded"
            result["issues"].append(f"Failed to check available models: {str(e)}")
        
        return result
    
    def verify_system_performance(self) -> Dict[str, Any]:
        """Verify system performance and resource availability."""
        result = {
            "status": "healthy",
            "details": {},
            "issues": []
        }
        
        try:
            import psutil
            
            # Check memory
            memory = psutil.virtual_memory()
            result["details"]["total_memory_gb"] = round(memory.total / (1024**3), 1)
            result["details"]["available_memory_gb"] = round(memory.available / (1024**3), 1)
            
            if memory.available < 4 * (1024**3):  # Less than 4GB available
                result["status"] = "degraded"
                result["issues"].append("Low available memory (< 4GB)")
            
            # Check disk space
            disk = psutil.disk_usage('.')
            result["details"]["disk_free_gb"] = round(disk.free / (1024**3), 1)
            
            if disk.free < 5 * (1024**3):  # Less than 5GB free
                result["status"] = "degraded"
                result["issues"].append("Low disk space (< 5GB free)")
            
            # Check CPU
            cpu_count = psutil.cpu_count()
            result["details"]["cpu_cores"] = cpu_count
            
            if cpu_count < 2:
                result["status"] = "degraded"
                result["issues"].append("Low CPU core count (< 2 cores)")
                
        except ImportError:
            result["status"] = "degraded"
            result["issues"].append("psutil not available for performance monitoring")
        except Exception as e:
            result["status"] = "degraded"
            result["issues"].append(f"Performance check failed: {str(e)}")
        
        return result
    
    def run_functional_test(self) -> Dict[str, Any]:
        """Run a basic functional test of the system."""
        result = {
            "status": "healthy",
            "details": {},
            "issues": []
        }
        
        if not self.python_exe.exists():
            result["status"] = "unhealthy"
            result["issues"].append("Cannot run functional test - Python not available")
            return result
        
        try:
            # Test basic import functionality
            test_script = '''
import sys
sys.path.insert(0, ".")

try:
    from query_engine import VintageStoryQueryEngine
    print("IMPORT_SUCCESS")
except Exception as e:
    print(f"IMPORT_ERROR: {e}")
    sys.exit(1)

try:
    # Test basic initialization (without actually loading models)
    engine = VintageStoryQueryEngine.__new__(VintageStoryQueryEngine)
    print("INIT_SUCCESS")
except Exception as e:
    print(f"INIT_ERROR: {e}")
    sys.exit(1)
'''
            
            test_result = subprocess.run(
                [str(self.python_exe), "-c", test_script],
                capture_output=True,
                text=True,
                timeout=30
            )
            
            if test_result.returncode == 0:
                output_lines = test_result.stdout.strip().split('\n')
                if "IMPORT_SUCCESS" in output_lines and "INIT_SUCCESS" in output_lines:
                    result["details"]["functional_test"] = "passed"
                else:
                    result["status"] = "degraded"
                    result["issues"].append("Functional test incomplete")
            else:
                result["status"] = "degraded"
                result["issues"].append(f"Functional test failed: {test_result.stderr}")
                
        except subprocess.TimeoutExpired:
            result["status"] = "degraded"
            result["issues"].append("Functional test timed out")
        except Exception as e:
            result["status"] = "degraded"
            result["issues"].append(f"Functional test error: {str(e)}")
        
        return result
    
    def run_comprehensive_verification(self) -> Dict[str, Any]:
        """Run all verification checks and return comprehensive results."""
        logger.info("🔍 Running comprehensive system verification...")
        
        verification_results = {
            "timestamp": time.time(),
            "platform": platform.system(),
            "python_version": sys.version,
            "checks": {},
            "overall_status": "healthy",
            "summary": {
                "total_checks": 0,
                "healthy_checks": 0,
                "degraded_checks": 0,
                "unhealthy_checks": 0
            },
            "recommendations": []
        }
        
        # Run all verification checks
        checks = [
            ("python_environment", self.verify_python_environment),
            ("required_files", self.verify_required_files),
            ("data_directories", self.verify_data_directories),
            ("lm_studio_connection", self.verify_lm_studio_connection),
            ("system_performance", self.verify_system_performance),
            ("functional_test", self.run_functional_test)
        ]
        
        for check_name, check_function in checks:
            logger.info(f"Running {check_name} check...")
            try:
                check_result = check_function()
                verification_results["checks"][check_name] = check_result
                
                # Update summary
                verification_results["summary"]["total_checks"] += 1
                if check_result["status"] == "healthy":
                    verification_results["summary"]["healthy_checks"] += 1
                elif check_result["status"] == "degraded":
                    verification_results["summary"]["degraded_checks"] += 1
                else:
                    verification_results["summary"]["unhealthy_checks"] += 1
                
                # Log issues
                for issue in check_result.get("issues", []):
                    logger.warning(f"  ⚠️ {issue}")
                    
            except Exception as e:
                logger.error(f"Check {check_name} failed with exception: {e}")
                verification_results["checks"][check_name] = {
                    "status": "unhealthy",
                    "details": {},
                    "issues": [f"Check failed with exception: {str(e)}"]
                }
                verification_results["summary"]["total_checks"] += 1
                verification_results["summary"]["unhealthy_checks"] += 1
        
        # Determine overall status
        if verification_results["summary"]["unhealthy_checks"] > 0:
            verification_results["overall_status"] = "unhealthy"
        elif verification_results["summary"]["degraded_checks"] > 0:
            verification_results["overall_status"] = "degraded"
        
        # Generate recommendations
        recommendations = []
        
        if verification_results["checks"].get("python_environment", {}).get("status") != "healthy":
            recommendations.append("Run setup script to create/fix Python virtual environment")
        
        if verification_results["checks"].get("data_directories", {}).get("status") != "healthy":
            if "Wiki data not found" in str(verification_results["checks"]["data_directories"].get("issues", [])):
                recommendations.append("Run 'make download' or 'setup.bat download' to fetch wiki data")
            if "Vector store not found" in str(verification_results["checks"]["data_directories"].get("issues", [])):
                recommendations.append("Run 'make ingest' or 'setup.bat ingest' to create vector embeddings")
        
        if verification_results["checks"].get("lm_studio_connection", {}).get("status") != "healthy":
            recommendations.append("Start LM Studio and load the required model for LLM functionality")
        
        if verification_results["checks"].get("system_performance", {}).get("status") != "healthy":
            recommendations.append("Consider upgrading system resources (RAM/disk space) for better performance")
        
        verification_results["recommendations"] = recommendations
        
        return verification_results
    
    def print_verification_report(self, results: Dict[str, Any]) -> None:
        """Print a formatted verification report."""
        print(f"\n{'='*60}")
        print("🔍 VINTAGE STORY RAG SYSTEM VERIFICATION REPORT")
        print(f"{'='*60}")
        
        print(f"\n📊 Overall Status: {results['overall_status'].upper()}")
        print(f"🕒 Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(results['timestamp']))}")
        print(f"💻 Platform: {results['platform']}")
        
        # Summary
        summary = results["summary"]
        print(f"\n📈 Summary:")
        print(f"  Total checks: {summary['total_checks']}")
        print(f"  ✅ Healthy: {summary['healthy_checks']}")
        print(f"  ⚠️ Degraded: {summary['degraded_checks']}")
        print(f"  ❌ Unhealthy: {summary['unhealthy_checks']}")
        
        # Detailed results
        print(f"\n🔍 Detailed Results:")
        for check_name, check_result in results["checks"].items():
            status_icon = {
                "healthy": "✅",
                "degraded": "⚠️", 
                "unhealthy": "❌"
            }.get(check_result["status"], "❓")
            
            print(f"\n  {status_icon} {check_name.replace('_', ' ').title()}: {check_result['status']}")
            
            # Show key details
            for key, value in check_result.get("details", {}).items():
                print(f"    • {key}: {value}")
            
            # Show issues
            for issue in check_result.get("issues", []):
                print(f"    ⚠️ {issue}")
        
        # Recommendations
        if results.get("recommendations"):
            print(f"\n💡 Recommendations:")
            for i, rec in enumerate(results["recommendations"], 1):
                print(f"  {i}. {rec}")
        
        print(f"\n{'='*60}")


def main():
    """Main entry point for verification script."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Verify Vintage Story RAG system setup")
    parser.add_argument("--venv-dir", default="venv", help="Virtual environment directory")
    parser.add_argument("--wiki-data-dir", default="wiki_data", help="Wiki data directory")
    parser.add_argument("--vector-store-dir", default="chroma_vs_wiki", help="Vector store directory")
    parser.add_argument("--lm-studio-url", default="http://localhost:1234/v1", help="LM Studio URL")
    parser.add_argument("--lm-studio-model", default="qwen/qwen3-4b-2507", help="LM Studio model")
    parser.add_argument("--json", action="store_true", help="Output results as JSON")
    parser.add_argument("--quiet", action="store_true", help="Suppress progress messages")
    
    args = parser.parse_args()
    
    if args.quiet:
        logger.remove()
        logger.add(sys.stderr, level="ERROR")
    
    # Create verifier and run checks
    verifier = SystemVerifier(
        venv_dir=args.venv_dir,
        wiki_data_dir=args.wiki_data_dir,
        vector_store_dir=args.vector_store_dir,
        lm_studio_url=args.lm_studio_url,
        lm_studio_model=args.lm_studio_model
    )
    
    results = verifier.run_comprehensive_verification()
    
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        verifier.print_verification_report(results)
    
    # Exit with appropriate code
    if results["overall_status"] == "unhealthy":
        sys.exit(1)
    elif results["overall_status"] == "degraded":
        sys.exit(2)
    else:
        sys.exit(0)


if __name__ == "__main__":
    main()