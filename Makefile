# Vintage Story Wiki RAG System - Automated Setup and Installation
# 
# This Makefile provides automated setup, installation, and management targets
# for the Vintage Story Wiki RAG system. It supports both Windows and Unix-like systems.
#
# Requirements: Python 3.11+, Make
# Optional: LM Studio for local LLM inference
#
# Usage:
#   make setup     - Complete setup pipeline (install + download + ingest)
#   make install   - Create virtual environment and install dependencies
#   make download  - Download and process Vintage Story wiki data
#   make ingest    - Create vector embeddings and store in ChromaDB
#   make serve     - Start the web interface on localhost:8080
#   make test      - Run test queries to verify system functionality
#   make clean     - Remove generated files and reset environment
#   make health    - Check system health and service status
#   make help      - Show this help message

# Configuration variables
PYTHON := python
VENV_DIR := venv
WIKI_DATA_DIR := wiki_data
VECTOR_STORE_DIR := chroma_vs_wiki
WEB_PORT := 8080
LM_STUDIO_URL := http://localhost:1234/v1
LM_STUDIO_MODEL := qwen/qwen3-4b-2507

# Detect operating system for cross-platform compatibility
ifeq ($(OS),Windows_NT)
    VENV_ACTIVATE := $(VENV_DIR)\Scripts\activate
    PYTHON_VENV := $(VENV_DIR)\Scripts\python.exe
    PIP_VENV := $(VENV_DIR)\Scripts\pip.exe
    RM_RF := rmdir /s /q
    MKDIR := mkdir
    SHELL_SEP := &
else
    VENV_ACTIVATE := $(VENV_DIR)/bin/activate
    PYTHON_VENV := $(VENV_DIR)/bin/python
    PIP_VENV := $(VENV_DIR)/bin/pip
    RM_RF := rm -rf
    MKDIR := mkdir -p
    SHELL_SEP := &&
endif

# Colors for output (if supported)
GREEN := \033[0;32m
YELLOW := \033[1;33m
RED := \033[0;31m
BLUE := \033[0;34m
NC := \033[0m # No Color

# Default target
.DEFAULT_GOAL := help

# Phony targets (don't correspond to files)
.PHONY: help setup install download ingest serve test clean health verify status test-unit test-integration test-performance test-accuracy test-all

help: ## Show this help message
	@echo "$(BLUE)Vintage Story Wiki RAG System - Makefile$(NC)"
	@echo ""
	@echo "$(GREEN)Available targets:$(NC)"
	@awk 'BEGIN {FS = ":.*?## "} /^[a-zA-Z_-]+:.*?## / {printf "  $(YELLOW)%-12s$(NC) %s\n", $$1, $$2}' $(MAKEFILE_LIST)
	@echo ""
	@echo "$(GREEN)Quick start:$(NC)"
	@echo "  make setup    # Complete setup (install + download + ingest)"
	@echo "  make serve    # Start web interface"
	@echo ""
	@echo "$(GREEN)Configuration:$(NC)"
	@echo "  PYTHON=$(PYTHON)"
	@echo "  VENV_DIR=$(VENV_DIR)"
	@echo "  WEB_PORT=$(WEB_PORT)"
	@echo "  LM_STUDIO_URL=$(LM_STUDIO_URL)"

setup: install download ingest ## Complete setup pipeline (install + download + ingest)
	@echo "$(GREEN)✅ Complete setup finished successfully!$(NC)"
	@echo ""
	@echo "$(BLUE)Next steps:$(NC)"
	@echo "  1. Start LM Studio and load the $(LM_STUDIO_MODEL) model"
	@echo "  2. Run 'make serve' to start the web interface"
	@echo "  3. Open http://localhost:$(WEB_PORT) in your browser"
	@echo ""
	@echo "$(BLUE)Or use the CLI:$(NC)"
	@echo "  $(PYTHON_VENV) cli.py \"How do I make steel?\""

install: $(VENV_DIR)/pyvenv.cfg ## Create virtual environment and install dependencies
	@echo "$(BLUE)📦 Installing Python dependencies...$(NC)"
	$(PIP_VENV) install --upgrade pip
	$(PIP_VENV) install -r requirements.txt
	@echo "$(GREEN)✅ Dependencies installed successfully$(NC)"

$(VENV_DIR)/pyvenv.cfg: requirements.txt ## Create virtual environment if it doesn't exist
	@echo "$(BLUE)🐍 Creating Python virtual environment...$(NC)"
	$(PYTHON) -m venv $(VENV_DIR)
	@echo "$(GREEN)✅ Virtual environment created at $(VENV_DIR)$(NC)"

download: install $(WIKI_DATA_DIR)/vs_wiki_articles.jsonl ## Download and process Vintage Story wiki data

$(WIKI_DATA_DIR)/vs_wiki_articles.jsonl: download_wiki.py
	@echo "$(BLUE)📥 Downloading and processing Vintage Story wiki...$(NC)"
	@echo "$(YELLOW)This may take several minutes depending on your internet connection$(NC)"
	$(PYTHON_VENV) download_wiki.py --data-dir $(WIKI_DATA_DIR)
	@echo "$(GREEN)✅ Wiki data downloaded and processed$(NC)"

ingest: download $(VECTOR_STORE_DIR)/.ingested ## Create vector embeddings and store in ChromaDB

$(VECTOR_STORE_DIR)/.ingested: ingest.py $(WIKI_DATA_DIR)/vs_wiki_articles.jsonl
	@echo "$(BLUE)🧠 Creating vector embeddings...$(NC)"
	@echo "$(YELLOW)This may take several minutes for embedding generation$(NC)"
	$(PYTHON_VENV) ingest.py --wiki-data-dir $(WIKI_DATA_DIR) --vector-store-dir $(VECTOR_STORE_DIR)
	@echo "$(GREEN)✅ Vector embeddings created and stored$(NC)"
	@touch $(VECTOR_STORE_DIR)/.ingested

serve: verify ## Start the web interface on localhost:8080
	@echo "$(BLUE)🚀 Starting web interface on http://localhost:$(WEB_PORT)$(NC)"
	@echo "$(YELLOW)Press Ctrl+C to stop the server$(NC)"
	@echo ""
	$(PYTHON_VENV) app.py

test: verify ## Run test queries to verify system functionality
	@echo "$(BLUE)🧪 Running system tests...$(NC)"
	@echo ""
	@echo "$(YELLOW)Test 1: Basic retrieval query$(NC)"
	$(PYTHON_VENV) cli.py "How do I make steel?" --verbose
	@echo ""
	@echo "$(YELLOW)Test 2: Animal domestication query$(NC)"
	$(PYTHON_VENV) cli.py "What animals can I domesticate?" --verbose
	@echo ""
	@echo "$(YELLOW)Test 3: Mining query$(NC)"
	$(PYTHON_VENV) cli.py "Where do I find copper ore?" --verbose
	@echo ""
	@echo "$(GREEN)✅ Test queries completed$(NC)"

health: install ## Check system health and service status
	@echo "$(BLUE)🔍 Running comprehensive health check...$(NC)"
	@echo ""
	$(PYTHON_VENV) -c "from error_handling import run_health_check; import json; result = run_health_check('$(VECTOR_STORE_DIR)', '$(LM_STUDIO_URL)', '$(LM_STUDIO_MODEL)'); print('Overall Status:', result['overall_status']); [print(f'{k}: {v}') for k, v in result['services'].items()]; result.get('recommendations') and [print(f'💡 {rec}') for rec in result['recommendations']]"
	@echo ""
	@echo "$(BLUE)📊 Collection Statistics:$(NC)"
	@if [ -d "$(VECTOR_STORE_DIR)" ]; then \
		$(PYTHON_VENV) ingest.py --info-only --vector-store-dir $(VECTOR_STORE_DIR); \
	else \
		echo "$(YELLOW)⚠️ Vector store not found. Run 'make ingest' first.$(NC)"; \
	fi

verify: ## Verify system setup and dependencies
	@echo "$(BLUE)🔍 Verifying system setup...$(NC)"
	@echo ""
	@echo "$(BLUE)Python environment:$(NC)"
	@$(PYTHON_VENV) --version || (echo "$(RED)❌ Python virtual environment not found$(NC)" && exit 1)
	@echo "$(GREEN)✅ Python virtual environment OK$(NC)"
	@echo ""
	@echo "$(BLUE)Required files:$(NC)"
	@if [ ! -f "requirements.txt" ]; then echo "$(RED)❌ requirements.txt not found$(NC)" && exit 1; fi
	@echo "✅ requirements.txt found"
	@if [ ! -f "download_wiki.py" ]; then echo "$(RED)❌ download_wiki.py not found$(NC)" && exit 1; fi
	@echo "✅ download_wiki.py found"
	@if [ ! -f "ingest.py" ]; then echo "$(RED)❌ ingest.py not found$(NC)" && exit 1; fi
	@echo "✅ ingest.py found"
	@if [ ! -f "query_engine.py" ]; then echo "$(RED)❌ query_engine.py not found$(NC)" && exit 1; fi
	@echo "✅ query_engine.py found"
	@if [ ! -f "app.py" ]; then echo "$(RED)❌ app.py not found$(NC)" && exit 1; fi
	@echo "✅ app.py found"
	@if [ ! -f "cli.py" ]; then echo "$(RED)❌ cli.py not found$(NC)" && exit 1; fi
	@echo "✅ cli.py found"
	@echo ""
	@echo "$(BLUE)Data directories:$(NC)"
	@if [ ! -d "$(WIKI_DATA_DIR)" ]; then echo "$(YELLOW)⚠️ Wiki data not found. Run 'make download' to fetch it.$(NC)"; else echo "✅ Wiki data directory exists"; fi
	@if [ ! -d "$(VECTOR_STORE_DIR)" ]; then echo "$(YELLOW)⚠️ Vector store not found. Run 'make ingest' to create it.$(NC)"; else echo "✅ Vector store directory exists"; fi
	@echo ""
	@echo "$(GREEN)✅ System verification completed$(NC)"

status: ## Show current system status
	@echo "$(BLUE)📊 Vintage Story RAG System Status$(NC)"
	@echo ""
	@echo "$(BLUE)Environment:$(NC)"
	@echo "  Virtual environment: $(if $(wildcard $(VENV_DIR)/pyvenv.cfg),$(GREEN)✅ Active$(NC),$(RED)❌ Not found$(NC))"
	@echo "  Python version: $$($(PYTHON_VENV) --version 2>/dev/null || echo 'Not available')"
	@echo ""
	@echo "$(BLUE)Data Status:$(NC)"
	@echo "  Wiki data: $(if $(wildcard $(WIKI_DATA_DIR)/vs_wiki_articles.jsonl),$(GREEN)✅ Available$(NC),$(YELLOW)⚠️ Not downloaded$(NC))"
	@echo "  Vector store: $(if $(wildcard $(VECTOR_STORE_DIR)/.ingested),$(GREEN)✅ Ready$(NC),$(YELLOW)⚠️ Not created$(NC))"
	@echo ""
	@echo "$(BLUE)Services:$(NC)"
	@echo "  Web interface: http://localhost:$(WEB_PORT)"
	@echo "  LM Studio: $(LM_STUDIO_URL)"
	@echo "  Model: $(LM_STUDIO_MODEL)"
	@echo ""
	@if [ -f "$(WIKI_DATA_DIR)/vs_wiki_articles.jsonl" ]; then \
		echo "$(BLUE)Statistics:$(NC)"; \
		echo "  Wiki articles: $$(wc -l < $(WIKI_DATA_DIR)/vs_wiki_articles.jsonl 2>/dev/null || echo 'Unknown')"; \
	fi
	@if [ -d "$(VECTOR_STORE_DIR)" ]; then \
		echo "  Vector store size: $$(du -sh $(VECTOR_STORE_DIR) 2>/dev/null | cut -f1 || echo 'Unknown')"; \
	fi

clean: ## Remove generated files and reset environment
	@echo "$(BLUE)🧹 Cleaning up generated files...$(NC)"
	@echo ""
	@echo "$(YELLOW)This will remove:$(NC)"
	@echo "  - Virtual environment ($(VENV_DIR))"
	@echo "  - Wiki data ($(WIKI_DATA_DIR))"
	@echo "  - Vector store ($(VECTOR_STORE_DIR))"
	@echo "  - Python cache files"
	@echo ""
	@read -p "Are you sure? [y/N] " -n 1 -r; \
	echo ""; \
	if [[ $$REPLY =~ ^[Yy]$$ ]]; then \
		echo "$(BLUE)Removing files...$(NC)"; \
		$(RM_RF) $(VENV_DIR) 2>/dev/null || true; \
		$(RM_RF) $(WIKI_DATA_DIR) 2>/dev/null || true; \
		$(RM_RF) $(VECTOR_STORE_DIR) 2>/dev/null || true; \
		$(RM_RF) __pycache__ 2>/dev/null || true; \
		$(RM_RF) *.pyc 2>/dev/null || true; \
		$(RM_RF) .pytest_cache 2>/dev/null || true; \
		echo "$(GREEN)✅ Cleanup completed$(NC)"; \
	else \
		echo "$(YELLOW)Cleanup cancelled$(NC)"; \
	fi

# Development and maintenance targets
dev-install: install ## Install development dependencies
	@echo "$(BLUE)📦 Installing development dependencies...$(NC)"
	$(PIP_VENV) install pytest pytest-cov black flake8 mypy
	@echo "$(GREEN)✅ Development dependencies installed$(NC)"

lint: install ## Run code linting
	@echo "$(BLUE)🔍 Running code linting...$(NC)"
	$(PYTHON_VENV) -m flake8 *.py --max-line-length=100 --ignore=E203,W503
	@echo "$(GREEN)✅ Linting completed$(NC)"

format: install ## Format code with black
	@echo "$(BLUE)🎨 Formatting code...$(NC)"
	$(PYTHON_VENV) -m black *.py --line-length=100
	@echo "$(GREEN)✅ Code formatting completed$(NC)"

benchmark: verify ## Run performance benchmarks
	@echo "$(BLUE)🏃 Running performance benchmarks...$(NC)"
	$(PYTHON_VENV) cli.py --benchmark --latency-target 0.1
	@echo "$(GREEN)✅ Benchmarks completed$(NC)"

# Backup and restore targets
backup: ## Create backup of vector store and wiki data
	@echo "$(BLUE)💾 Creating backup...$(NC)"
	@BACKUP_DIR="backup_$$(date +%Y%m%d_%H%M%S)"; \
	$(MKDIR) $$BACKUP_DIR; \
	if [ -d "$(WIKI_DATA_DIR)" ]; then cp -r $(WIKI_DATA_DIR) $$BACKUP_DIR/; fi; \
	if [ -d "$(VECTOR_STORE_DIR)" ]; then cp -r $(VECTOR_STORE_DIR) $$BACKUP_DIR/; fi; \
	echo "$(GREEN)✅ Backup created in $$BACKUP_DIR$(NC)"

# Quick development workflow targets
quick-test: ## Quick test with a single query (no full benchmark)
	@echo "$(BLUE)⚡ Quick system test...$(NC)"
	$(PYTHON_VENV) cli.py "How do I make steel?" --fast --quiet

serve-dev: verify ## Start development server with auto-reload
	@echo "$(BLUE)🚀 Starting development server with auto-reload...$(NC)"
	$(PYTHON_VENV) -c "import uvicorn; uvicorn.run('app:app', host='0.0.0.0', port=$(WEB_PORT), reload=True)"

# Information targets
info: ## Show detailed system information
	@echo "$(BLUE)ℹ️ System Information$(NC)"
	@echo ""
	@echo "$(BLUE)Project:$(NC) Vintage Story Wiki RAG System"
	@echo "$(BLUE)Version:$(NC) 1.0.0"
	@echo "$(BLUE)Python:$(NC) $$($(PYTHON_VENV) --version 2>/dev/null || echo 'Not available')"
	@echo "$(BLUE)Platform:$(NC) $$($(PYTHON_VENV) -c 'import platform; print(platform.system(), platform.release())' 2>/dev/null || echo 'Unknown')"
	@echo ""
	@echo "$(BLUE)Directories:$(NC)"
	@echo "  Virtual environment: $(VENV_DIR)"
	@echo "  Wiki data: $(WIKI_DATA_DIR)"
	@echo "  Vector store: $(VECTOR_STORE_DIR)"
	@echo ""
	@echo "$(BLUE)Configuration:$(NC)"
	@echo "  Web port: $(WEB_PORT)"
	@echo "  LM Studio URL: $(LM_STUDIO_URL)"
	@echo "  LM Studio model: $(LM_STUDIO_MODEL)"
	@echo ""
	@echo "$(BLUE)Key files:$(NC)"
	@ls -la *.py 2>/dev/null || dir *.py 2>/dev/null || echo "  Python files not found"

# Update targets
update-deps: install ## Update Python dependencies to latest versions
	@echo "$(BLUE)📦 Updating Python dependencies...$(NC)"
	$(PIP_VENV) install --upgrade pip
	$(PIP_VENV) install --upgrade -r requirements.txt
	@echo "$(GREEN)✅ Dependencies updated$(NC)"

refresh-wiki: ## Re-download and re-process wiki data
	@echo "$(BLUE)🔄 Refreshing wiki data...$(NC)"
	$(RM_RF) $(WIKI_DATA_DIR) 2>/dev/null || true
	$(RM_RF) $(VECTOR_STORE_DIR) 2>/dev/null || true
	$(MAKE) download
	$(MAKE) ingest
	@echo "$(GREEN)✅ Wiki data refreshed$(NC)"

# Troubleshooting targets
doctor: ## Run comprehensive system diagnostics
	@echo "$(BLUE)🩺 Running system diagnostics...$(NC)"
	@echo ""
	@$(MAKE) verify
	@echo ""
	@$(MAKE) health
	@echo ""
	@echo "$(BLUE)🔧 Troubleshooting tips:$(NC)"
	@echo "  - If LM Studio connection fails, ensure it's running on $(LM_STUDIO_URL)"
	@echo "  - If vector store is missing, run 'make ingest'"
	@echo "  - If wiki data is missing, run 'make download'"
	@echo "  - For permission issues, check file/directory permissions"
	@echo "  - For Python issues, try 'make clean' then 'make setup'"

reset: clean setup ## Complete reset and setup (clean + setup)
	@echo "$(GREEN)✅ System reset and setup completed$(NC)"

# Help for specific components
help-cli: ## Show CLI usage help
	@echo "$(BLUE)CLI Usage Help$(NC)"
	@echo ""
	$(PYTHON_VENV) cli.py --help

help-api: ## Show API documentation info
	@echo "$(BLUE)API Documentation$(NC)"
	@echo ""
	@echo "Once the server is running (make serve), visit:"
	@echo "  📖 Interactive docs: http://localhost:$(WEB_PORT)/docs"
	@echo "  📋 ReDoc docs: http://localhost:$(WEB_PORT)/redoc"
	@echo "  🌐 Web interface: http://localhost:$(WEB_PORT)"

# Advanced targets for power users
profile: verify ## Run performance profiling
	@echo "$(BLUE)📊 Running performance profiling...$(NC)"
	$(PYTHON_VENV) -m cProfile -o profile.stats cli.py "How do I make steel?" --llm
	$(PYTHON_VENV) -c "import pstats; p = pstats.Stats('profile.stats'); p.sort_stats('cumulative').print_stats(20)"
	@echo "$(GREEN)✅ Profiling completed (saved to profile.stats)$(NC)"

memory-test: verify ## Test memory usage
	@echo "$(BLUE)🧠 Testing memory usage...$(NC)"
	$(PYTHON_VENV) -c "import psutil, os; from query_engine import VintageStoryQueryEngine; print(f'Memory before: {psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024:.1f} MB'); engine = VintageStoryQueryEngine('$(VECTOR_STORE_DIR)', '$(LM_STUDIO_URL)', '$(LM_STUDIO_MODEL)'); print(f'Memory after init: {psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024:.1f} MB'); result = engine.query('How do I make steel?'); print(f'Memory after query: {psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024:.1f} MB')"
	@echo "$(GREEN)✅ Memory test completed$(NC)"

# Comprehensive Test Suite Targets
test-unit: install ## Run unit tests for core components
	@echo "$(BLUE)🧪 Running unit tests...$(NC)"
	$(PYTHON_VENV) run_tests.py --test-type unit
	@echo "$(GREEN)✅ Unit tests completed$(NC)"

test-integration: verify ## Run integration tests for end-to-end workflows
	@echo "$(BLUE)🔗 Running integration tests...$(NC)"
	$(PYTHON_VENV) run_tests.py --test-type integration
	@echo "$(GREEN)✅ Integration tests completed$(NC)"

test-performance: verify ## Run performance benchmarks (sub-100ms target)
	@echo "$(BLUE)⚡ Running performance tests...$(NC)"
	$(PYTHON_VENV) run_tests.py --test-type performance --performance-target 100
	@echo "$(GREEN)✅ Performance tests completed$(NC)"

test-accuracy: verify ## Run accuracy evaluation (85% helpfulness target)
	@echo "$(BLUE)🎯 Running accuracy tests...$(NC)"
	$(PYTHON_VENV) run_tests.py --test-type accuracy --accuracy-target 0.85
	@echo "$(GREEN)✅ Accuracy tests completed$(NC)"

test-all: verify ## Run comprehensive test suite (all test types)
	@echo "$(BLUE)🏁 Running comprehensive test suite...$(NC)"
	@echo "$(YELLOW)This will run unit, integration, performance, and accuracy tests$(NC)"
	@echo ""
	$(PYTHON_VENV) run_tests.py --test-type all
	@echo "$(GREEN)✅ Comprehensive test suite completed$(NC)"

test-with-llm: verify ## Run all tests with LLM generation enabled (requires LM Studio)
	@echo "$(BLUE)🤖 Running tests with LLM generation...$(NC)"
	@echo "$(YELLOW)Ensure LM Studio is running with the $(LM_STUDIO_MODEL) model$(NC)"
	@echo ""
	$(PYTHON_VENV) run_tests.py --test-type all --enable-llm
	@echo "$(GREEN)✅ LLM tests completed$(NC)"

test-quick: verify ## Run quick test suite with reduced scope
	@echo "$(BLUE)⚡ Running quick test suite...$(NC)"
	$(PYTHON_VENV) run_tests.py --test-type all --quick
	@echo "$(GREEN)✅ Quick tests completed$(NC)"

test-steel: verify ## Run tests focused on steel production questions
	@echo "$(BLUE)🔨 Running steel production accuracy tests...$(NC)"
	$(PYTHON_VENV) accuracy_evaluation.py --topic steel_production
	@echo "$(GREEN)✅ Steel production tests completed$(NC)"

test-animals: verify ## Run tests focused on animal domestication questions
	@echo "$(BLUE)🐄 Running animal domestication accuracy tests...$(NC)"
	$(PYTHON_VENV) accuracy_evaluation.py --topic animal_domestication
	@echo "$(GREEN)✅ Animal domestication tests completed$(NC)"

test-mining: verify ## Run tests focused on ore mining questions
	@echo "$(BLUE)⛏️ Running ore mining accuracy tests...$(NC)"
	$(PYTHON_VENV) accuracy_evaluation.py --topic ore_mining
	@echo "$(GREEN)✅ Ore mining tests completed$(NC)"

test-benchmark-only: verify ## Run only performance benchmarks
	@echo "$(BLUE)📊 Running performance benchmarks...$(NC)"
	$(PYTHON_VENV) performance_benchmarks.py --test-type comprehensive
	@echo "$(GREEN)✅ Performance benchmarks completed$(NC)"

test-accuracy-only: verify ## Run only accuracy evaluation
	@echo "$(BLUE)🎯 Running accuracy evaluation...$(NC)"
	$(PYTHON_VENV) accuracy_evaluation.py --save-report
	@echo "$(GREEN)✅ Accuracy evaluation completed$(NC)"

# Offline Operation Verification Targets
verify-offline: install ## Run offline operation verification
	@echo "$(BLUE)🔒 Running offline operation verification...$(NC)"
	$(PYTHON_VENV) offline_verification.py --vector-store-dir $(VECTOR_STORE_DIR) --lm-studio-url $(LM_STUDIO_URL) --model $(LM_STUDIO_MODEL)
	@echo "$(GREEN)✅ Offline verification completed$(NC)"

verify-offline-strict: install ## Run strict offline verification (fail on any network dependencies)
	@echo "$(BLUE)🔒 Running strict offline verification...$(NC)"
	$(PYTHON_VENV) offline_verification.py --strict-mode --vector-store-dir $(VECTOR_STORE_DIR) --lm-studio-url $(LM_STUDIO_URL) --model $(LM_STUDIO_MODEL)
	@echo "$(GREEN)✅ Strict offline verification completed$(NC)"

enforce-offline: install ## Enforce offline mode and verify operation
	@echo "$(BLUE)🔒 Enforcing offline mode...$(NC)"
	$(PYTHON_VENV) offline_verification.py --enforce-offline --vector-store-dir $(VECTOR_STORE_DIR) --lm-studio-url $(LM_STUDIO_URL) --model $(LM_STUDIO_MODEL)
	@echo "$(GREEN)✅ Offline mode enforced and verified$(NC)"

test-offline: install ## Test offline verification functionality
	@echo "$(BLUE)🧪 Testing offline verification system...$(NC)"
	$(PYTHON_VENV) test_offline_verification.py
	@echo "$(GREEN)✅ Offline verification tests completed$(NC)"

health-offline: install ## Run health check with offline verification
	@echo "$(BLUE)🔍 Running health check with offline verification...$(NC)"
	$(PYTHON_VENV) -c "from error_handling import run_health_check; import json; result = run_health_check('$(VECTOR_STORE_DIR)', '$(LM_STUDIO_URL)', '$(LM_STUDIO_MODEL)', include_offline_check=True); print('Overall Status:', result['overall_status']); [print(f'{k}: {v}') for k, v in result['services'].items()]; result.get('offline_operation') and print('Offline Mode:', result['offline_operation'].get('offline_mode', 'unknown')); result.get('recommendations') and [print(f'💡 {rec}') for rec in result['recommendations']]"
	@echo "$(GREEN)✅ Health check with offline verification completed$(NC)"