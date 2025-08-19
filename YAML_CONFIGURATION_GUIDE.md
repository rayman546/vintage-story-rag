# YAML Configuration Guide

This guide provides comprehensive documentation for configuring the Vintage Story RAG system using YAML configuration files.

## Overview

The Vintage Story RAG system supports flexible configuration through YAML files, allowing you to customize model selection, performance settings, and system behavior. Configuration files support both nested and flat structures with comprehensive validation and error handling.

## Configuration File Structure

### Nested Structure (Recommended)

The nested structure organizes configuration options into logical groups:

```yaml
models:
  embedding:
    name: "all-MiniLM-L6-v2"
    device: "auto"
    backend: "pytorch"
  reranker:
    name: "cross-encoder/ms-marco-MiniLM-L6-v2"
    device: "auto"
    backend: "pytorch"
  generation:
    lm_studio_url: "http://localhost:1234/v1"
    model_name: "qwen3-4b-instruct"
    api_key: "lm-studio"
    temperature: 0.7
    max_tokens: 500
    top_p: 0.8

retrieval:
  k: 10
  rerank_k: 5

performance:
  enable_warnings: true
  target_latency_ms: 100.0
  memory_limit_mb: 4096
```

### Flat Structure (Also Supported)

For simpler configurations, you can use a flat structure:

```yaml
embedding_model: "all-MiniLM-L6-v2"
embedding_device: "auto"
embedding_backend: "pytorch"
reranker_model: "cross-encoder/ms-marco-MiniLM-L6-v2"
reranker_device: "auto"
reranker_backend: "pytorch"
lm_studio_url: "http://localhost:1234/v1"
lm_studio_model: "qwen3-4b-instruct"
llm_temperature: 0.7
llm_max_tokens: 500
llm_top_p: 0.8
retrieval_k: 10
rerank_k: 5
enable_performance_warnings: true
performance_target_ms: 100.0
memory_limit_mb: 4096
```

## Configuration Options

### Embedding Model Configuration

Controls the sentence embedding model used for document and query vectorization.

```yaml
models:
  embedding:
    name: "all-MiniLM-L6-v2"  # Model name from sentence-transformers
    device: "auto"             # Device: "auto", "cpu", "cuda"
    backend: "pytorch"         # Backend: "pytorch", "onnx", "openvino"
```

**Available Models:**
- `all-MiniLM-L6-v2` - Fast, small model (384 dimensions, ~90MB)
- `all-mpnet-base-v2` - Higher quality model (768 dimensions, ~420MB)
- `all-distilroberta-v1` - RoBERTa-based model (768 dimensions, ~290MB)

**Device Options:**
- `auto` - Automatically select best available device
- `cpu` - Force CPU usage
- `cuda` - Use NVIDIA GPU (requires CUDA)

**Backend Options:**
- `pytorch` - Standard PyTorch backend (most compatible)
- `onnx` - Optimized ONNX runtime (faster inference)
- `openvino` - Intel OpenVINO backend (CPU optimization)

### Reranking Model Configuration

Controls the cross-encoder model used for reranking retrieved documents.

```yaml
models:
  reranker:
    name: "cross-encoder/ms-marco-MiniLM-L6-v2"  # Cross-encoder model name
    device: "auto"                                # Device selection
    backend: "pytorch"                            # Backend selection
```

**Available Models:**
- `cross-encoder/ms-marco-MiniLM-L6-v2` - Fast reranker (~90MB)
- `cross-encoder/ms-marco-MiniLM-L12-v2` - Higher quality reranker (~130MB)

### Generation Model Configuration

Controls the language model used for generating responses via LM Studio.

```yaml
models:
  generation:
    lm_studio_url: "http://localhost:1234/v1"  # LM Studio API endpoint
    model_name: "qwen3-4b-instruct"            # Model name in LM Studio
    api_key: "lm-studio"                       # API key (not required for LM Studio)
    temperature: 0.7                           # Generation temperature (0.0-2.0)
    max_tokens: 500                            # Maximum tokens to generate
    top_p: 0.8                                 # Top-p sampling (0.0-1.0)
```

**Generation Parameters:**
- `temperature` - Controls randomness (0.0 = deterministic, 2.0 = very random)
- `max_tokens` - Maximum response length (1-8192)
- `top_p` - Nucleus sampling threshold (0.0-1.0)

### Retrieval Configuration

Controls document retrieval and reranking behavior.

```yaml
retrieval:
  k: 10        # Number of documents to retrieve initially
  rerank_k: 5  # Number of top documents to rerank
```

**Parameters:**
- `k` - Initial retrieval count (1-100)
- `rerank_k` - Reranking count (1-50, should be ≤ k)

### Performance Configuration

Controls performance monitoring and resource limits.

```yaml
performance:
  enable_warnings: true      # Show performance warnings
  target_latency_ms: 100.0   # Target response time in milliseconds
  memory_limit_mb: 4096      # Memory limit in megabytes
```

**Parameters:**
- `enable_warnings` - Enable/disable performance warnings
- `target_latency_ms` - Target response time (1.0-10000.0)
- `memory_limit_mb` - Memory limit (100-32768)

## Configuration Examples

### Speed-Optimized Configuration

For applications requiring fast response times:

```yaml
models:
  embedding:
    name: "all-MiniLM-L6-v2"
    device: "cuda"
    backend: "onnx"
  reranker:
    name: "cross-encoder/ms-marco-MiniLM-L6-v2"
    device: "cuda"
    backend: "onnx"
  generation:
    temperature: 0.3
    max_tokens: 300

retrieval:
  k: 8
  rerank_k: 3

performance:
  target_latency_ms: 50.0
```

### Quality-Optimized Configuration

For applications prioritizing answer quality:

```yaml
models:
  embedding:
    name: "all-mpnet-base-v2"
    device: "cuda"
    backend: "pytorch"
  reranker:
    name: "cross-encoder/ms-marco-MiniLM-L12-v2"
    device: "cuda"
    backend: "pytorch"
  generation:
    temperature: 0.7
    max_tokens: 800

retrieval:
  k: 15
  rerank_k: 8

performance:
  target_latency_ms: 200.0
  memory_limit_mb: 8192
```

### CPU-Only Configuration

For systems without GPU acceleration:

```yaml
models:
  embedding:
    name: "all-MiniLM-L6-v2"
    device: "cpu"
    backend: "pytorch"
  reranker:
    name: "cross-encoder/ms-marco-MiniLM-L6-v2"
    device: "cpu"
    backend: "pytorch"

performance:
  target_latency_ms: 300.0
  memory_limit_mb: 4096
```

## Configuration Validation

The system performs comprehensive validation on configuration files:

### Schema Validation
- Validates all field names and types
- Ensures required fields are present
- Checks value ranges and constraints

### Value Sanitization
- Clamps numeric values to valid ranges
- Converts device names (e.g., "gpu" → "cuda")
- Adds missing URL protocols
- Normalizes backend names

### Error Handling
- Clear error messages for invalid YAML syntax
- Specific validation errors with suggestions
- Graceful fallback to default values when possible

## Loading Configuration Files

### Using the CLI

```bash
python cli.py "How do I make steel?" --config-file config.yaml
```

### Using the Python API

```python
from model_config import ConfigurationLoader

loader = ConfigurationLoader()
config = loader.load_configuration(config_file_path="config.yaml")
```

### Configuration Precedence

When multiple configuration sources are present, they are merged with the following precedence:

1. **CLI Arguments** (highest precedence)
2. **Environment Variables**
3. **Configuration Files**
4. **Default Values** (lowest precedence)

## Best Practices

### File Organization
- Use descriptive filenames (e.g., `production.yaml`, `development.yaml`)
- Store configuration files in a dedicated directory
- Version control your configuration files
- Document any custom settings with comments

### Performance Tuning
- Start with default settings and measure performance
- Use speed-optimized settings for real-time applications
- Use quality-optimized settings for research or analysis
- Monitor memory usage and adjust limits accordingly

### Security Considerations
- Keep configuration files in secure locations
- Use environment variables for sensitive settings
- Validate configuration files before deployment
- Regular review and update of configuration settings

## Troubleshooting

### Common Issues

**YAML Syntax Errors:**
```
yaml.YAMLError: Invalid YAML in configuration file
```
- Check indentation (use spaces, not tabs)
- Ensure proper YAML syntax
- Validate with a YAML linter

**Invalid Model Names:**
```
ValueError: Missing required configuration fields: ['embedding_model']
```
- Verify model names are correct
- Check that all required fields are present
- Ensure model names match available models

**Device/Backend Issues:**
```
Warning: Invalid device value 'gpu', using 'auto'
```
- Use correct device names: "auto", "cpu", "cuda"
- Ensure CUDA is available when using "cuda"
- Check backend compatibility with your system

### Validation Messages

The system provides helpful validation messages:
- ✅ Configuration loaded successfully
- ⚠️ Warnings for suboptimal settings
- ❌ Errors for invalid configurations
- 💡 Recommendations for improvements

## Advanced Features

### Environment Variable Integration

Configuration files work seamlessly with environment variables:

```yaml
# config.yaml
lm_studio_url: "http://localhost:1234/v1"
```

```bash
# Override with environment variable
export VINTAGE_STORY_LM_STUDIO_URL="http://remote-server:8080/v1"
```

### Configuration Saving

Save current configuration to a file:

```python
loader = ConfigurationLoader()
config = loader.load_configuration(cli_args={"embedding_model": "all-mpnet-base-v2"})
loader.save_configuration(config, "saved_config.yaml")
```

### Sample File Generation

Generate a sample configuration file:

```python
loader = ConfigurationLoader()
loader.create_sample_config_file("sample_config.yaml")
```

This creates a fully documented sample file with all available options and explanations.