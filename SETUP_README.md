# Vintage Story RAG System - Setup and Installation Guide

This document provides comprehensive instructions for setting up and managing the Vintage Story Wiki RAG system using the automated setup scripts.

## Quick Start

### Windows Users
```bash
# Complete setup (recommended)
setup.bat setup

# Start the web interface
setup.bat serve
```

### Linux/Mac Users (with Make)
```bash
# Complete setup (recommended)
make setup

# Start the web interface
make serve
```

### Manual Python Setup (All Platforms)
```bash
# If you prefer to use Python directly
python setup_verification.py  # Check system status
```

## Available Commands

### Core Setup Commands

| Command | Windows | Linux/Mac | Description |
|---------|---------|-----------|-------------|
| Complete Setup | `setup.bat setup` | `make setup` | Full installation pipeline |
| Install Dependencies | `setup.bat install` | `make install` | Create venv and install packages |
| Download Wiki Data | `setup.bat download` | `make download` | Fetch and process wiki content |
| Create Embeddings | `setup.bat ingest` | `make ingest` | Generate vector embeddings |
| Start Web Server | `setup.bat serve` | `make serve` | Launch web interface |

### Verification and Testing

| Command | Windows | Linux/Mac | Description |
|---------|---------|-----------|-------------|
| System Health | `setup.bat health` | `make health` | Comprehensive health check |
| Verify Setup | `setup.bat verify` | `make verify` | Verify installation |
| System Status | `setup.bat status` | `make status` | Show current status |
| Run Tests | `setup.bat test` | `make test` | Execute test queries |

### Maintenance Commands

| Command | Windows | Linux/Mac | Description |
|---------|---------|-----------|-------------|
| Clean Up | `setup.bat clean` | `make clean` | Remove generated files |
| System Info | `setup.bat info` | `make info` | Show system information |
| Help | `setup.bat help` | `make help` | Display available commands |

## Setup Process Details

### 1. Installation (`install`)
- Creates Python virtual environment in `venv/` directory
- Upgrades pip to latest version
- Installs all required dependencies from `requirements.txt`
- Verifies installation of key packages

**Requirements:**
- Python 3.11 or higher
- Internet connection for package downloads

### 2. Wiki Data Download (`download`)
- Downloads complete Vintage Story Wiki XML dump
- Processes and cleans wiki markup
- Converts to structured JSONL format
- Filters out stub articles (< 100 characters)
- Saves processed data to `wiki_data/vs_wiki_articles.jsonl`

**Expected Output:**
- ~2,400+ wiki articles
- ~50-100MB of processed data
- Processing time: 2-5 minutes

### 3. Vector Embedding Creation (`ingest`)
- Chunks articles using recursive text splitting (400 chars, 50 overlap)
- Generates embeddings using all-MiniLM-L6-v2 model
- Stores vectors in ChromaDB with persistent storage
- Creates searchable index for RAG queries

**Expected Output:**
- ~15,000+ text chunks
- ~1-2GB vector database
- Processing time: 5-15 minutes

### 4. Web Interface (`serve`)
- Starts FastAPI web server on localhost:8080
- Provides clean HTML interface for queries
- Exposes REST API endpoints
- Includes automatic OpenAPI documentation

**Access Points:**
- Web Interface: http://localhost:8080
- API Documentation: http://localhost:8080/docs
- Health Check: http://localhost:8080/api/health

## System Requirements

### Minimum Requirements
- **OS:** Windows 10+, macOS 10.14+, or Linux
- **Python:** 3.11 or higher
- **RAM:** 8GB (4GB available)
- **Storage:** 5GB free space
- **CPU:** 2+ cores recommended

### Recommended Requirements
- **RAM:** 16GB (8GB available)
- **Storage:** 10GB free space (SSD preferred)
- **CPU:** 4+ cores for better performance

### Optional Requirements
- **LM Studio:** For local LLM inference and natural language answers
- **Make:** For Linux/Mac users (Windows users can use setup.bat)

## Configuration

### Environment Variables
You can customize the setup by setting these environment variables:

```bash
# Python executable (default: python)
export PYTHON=python3.11

# Virtual environment directory (default: venv)
export VENV_DIR=my_venv

# Wiki data directory (default: wiki_data)
export WIKI_DATA_DIR=my_wiki_data

# Vector store directory (default: chroma_vs_wiki)
export VECTOR_STORE_DIR=my_vectors

# Web server port (default: 8080)
export WEB_PORT=9000

# LM Studio configuration
export LM_STUDIO_URL=http://localhost:1234/v1
export LM_STUDIO_MODEL=qwen/qwen3-4b-2507
```

### LM Studio Setup (Optional)
For natural language answer generation:

1. Download and install [LM Studio](https://lmstudio.ai/)
2. Load a compatible model (recommended: qwen/qwen3-4b-2507)
3. Start the local server on port 1234
4. The system will automatically detect and use the LLM

## Troubleshooting

### Common Issues

#### "Python not found"
- **Solution:** Install Python 3.11+ and add to PATH
- **Windows:** Download from python.org or Microsoft Store
- **Mac:** Use Homebrew: `brew install python@3.11`
- **Linux:** Use package manager: `sudo apt install python3.11`

#### "Virtual environment creation failed"
- **Solution:** Ensure Python venv module is available
- **Command:** `python -m pip install --upgrade pip setuptools`

#### "Wiki download failed"
- **Solution:** Check internet connection and retry
- **Alternative:** Download manually and place in `wiki_data/` directory

#### "Vector store creation failed"
- **Solution:** Ensure sufficient disk space and memory
- **Check:** Run `setup.bat verify` or `make verify` for diagnostics

#### "LM Studio connection failed"
- **Solution:** Start LM Studio and load a compatible model
- **Note:** LLM functionality is optional; retrieval still works

#### "Web server won't start"
- **Solution:** Check if port 8080 is available
- **Alternative:** Set different port with `WEB_PORT` environment variable

### Diagnostic Commands

```bash
# Comprehensive system check
setup.bat health        # Windows
make health             # Linux/Mac

# Detailed verification
python setup_verification.py

# Check specific components
setup.bat verify        # Windows
make verify             # Linux/Mac
```

### Performance Issues

#### Slow Query Response
- **Check:** Available memory and CPU usage
- **Solution:** Close other applications or upgrade hardware
- **Alternative:** Use fast mode: `python cli.py "query" --fast`

#### Large Memory Usage
- **Normal:** 2-4GB during ingestion, 1-2GB during queries
- **Solution:** Ensure sufficient RAM or use smaller batch sizes

#### Disk Space Issues
- **Check:** `setup.bat status` shows disk usage
- **Solution:** Clean up with `setup.bat clean` and re-run setup

## Advanced Usage

### Development Mode
```bash
# Install development dependencies
make dev-install        # Linux/Mac only

# Run with auto-reload
make serve-dev          # Linux/Mac only

# Code formatting and linting
make format lint        # Linux/Mac only
```

### Performance Benchmarking
```bash
# Run performance tests
setup.bat test          # Windows
make benchmark          # Linux/Mac (more comprehensive)

# Quick performance check
python cli.py --benchmark
```

### Backup and Restore
```bash
# Create backup
make backup             # Linux/Mac only

# Clean and rebuild
setup.bat clean         # Windows
setup.bat setup         # Windows

make clean setup        # Linux/Mac
```

## File Structure

After successful setup, your directory should look like:

```
vintage-story-rag/
├── venv/                           # Python virtual environment
├── wiki_data/                      # Downloaded and processed wiki data
│   ├── vs_wiki_dump.xml           # Raw wiki XML dump
│   └── vs_wiki_articles.jsonl     # Processed articles
├── chroma_vs_wiki/                 # Vector database
│   ├── chroma.sqlite3             # ChromaDB database
│   └── .ingested                  # Ingestion completion marker
├── setup.bat                      # Windows setup script
├── Makefile                       # Linux/Mac setup script
├── setup_verification.py          # System verification tool
├── requirements.txt               # Python dependencies
├── download_wiki.py               # Wiki processing module
├── ingest.py                      # Vector embedding module
├── query_engine.py                # RAG query engine
├── cli.py                         # Command-line interface
├── app.py                         # Web interface
└── error_handling.py              # Error handling utilities
```

## Support

### Getting Help
1. Run diagnostic commands: `setup.bat health` or `make health`
2. Check the verification report: `python setup_verification.py`
3. Review log files in the `logs/` directory (if present)
4. Consult the main project documentation

### Reporting Issues
When reporting issues, please include:
- Operating system and Python version
- Output of `setup.bat status` or `make status`
- Full error messages and stack traces
- Steps to reproduce the problem

### Performance Optimization
- Use SSD storage for better I/O performance
- Ensure adequate RAM (16GB recommended)
- Close unnecessary applications during setup
- Consider using fast mode for sub-100ms queries

---

**Note:** This setup system is designed to be robust and handle various system configurations. If you encounter issues not covered in this guide, the diagnostic tools should provide specific guidance for your situation.