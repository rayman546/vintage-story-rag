# Configuration Examples

This directory contains example YAML configuration files for different use cases and deployment scenarios.

## Available Examples

### 🚀 Speed-Optimized Configuration (`speed_optimized.yaml`)
- **Use Case**: Real-time applications requiring sub-100ms responses
- **Features**: Fastest models, ONNX backends, GPU acceleration, minimal retrieval
- **Target Latency**: 50ms
- **Memory Usage**: Conservative (2GB)

### 🎯 Quality-Optimized Configuration (`quality_optimized.yaml`)
- **Use Case**: Research, analysis, or when accuracy is paramount
- **Features**: High-quality models, comprehensive retrieval, longer responses
- **Target Latency**: 200ms
- **Memory Usage**: Higher (8GB)

### 💻 CPU-Only Configuration (`cpu_only.yaml`)
- **Use Case**: Systems without GPU acceleration
- **Features**: CPU-optimized models, conservative settings
- **Target Latency**: 300ms
- **Memory Usage**: Standard (4GB)

### 🔧 Development Configuration (`development.yaml`)
- **Use Case**: Development and testing environments
- **Features**: Fast models, extensive logging, consistent results
- **Target Latency**: 100ms
- **Memory Usage**: Conservative (2GB)

### 🏭 Production Configuration (`production.yaml`)
- **Use Case**: Production deployment
- **Features**: Balanced performance and quality, optimized backends
- **Target Latency**: 100ms
- **Memory Usage**: Production-ready (6GB)

## Usage

### Using with CLI
```bash
python cli.py "How do I make steel?" --config-file config_examples/speed_optimized.yaml
```

### Using with Python API
```python
from model_config import ConfigurationLoader

loader = ConfigurationLoader()
config = loader.load_configuration(config_file_path="config_examples/quality_optimized.yaml")
```

### Using with Web Interface
Copy the desired configuration to `model_config.yaml` in the project root:
```bash
cp config_examples/production.yaml model_config.yaml
python app.py
```

## Customization

These examples serve as starting points. You can:

1. **Copy and modify** any example to suit your specific needs
2. **Mix and match** settings from different examples
3. **Override** specific settings using environment variables or CLI arguments
4. **Create new examples** for your specific use cases

## Performance Comparison

| Configuration | Latency Target | Memory Usage | Quality Level | Use Case |
|---------------|----------------|--------------|---------------|----------|
| Speed         | 50ms          | 2GB          | Good          | Real-time |
| Quality       | 200ms         | 8GB          | Excellent     | Research |
| CPU-Only      | 300ms         | 4GB          | Good          | No GPU |
| Development   | 100ms         | 2GB          | Good          | Testing |
| Production    | 100ms         | 6GB          | Very Good     | Deployment |

## Model Selection Guide

### Embedding Models
- **all-MiniLM-L6-v2**: Fastest, smallest (384 dim, 90MB)
- **all-mpnet-base-v2**: Highest quality (768 dim, 420MB)
- **all-distilroberta-v1**: Balanced (768 dim, 290MB)

### Reranking Models
- **cross-encoder/ms-marco-MiniLM-L6-v2**: Fast (90MB)
- **cross-encoder/ms-marco-MiniLM-L12-v2**: Higher quality (130MB)

### Backend Selection
- **pytorch**: Most compatible, good for development
- **onnx**: Optimized inference, best for production
- **openvino**: Intel CPU optimization

## Environment-Specific Considerations

### Development
- Use fast models for quick iteration
- Enable all warnings and logging
- Use consistent settings for reproducible results

### Testing
- Use deterministic settings (low temperature)
- Fast models to reduce test execution time
- Conservative resource limits

### Production
- Balance performance and quality
- Disable warnings to reduce log noise
- Use optimized backends (ONNX)
- Set appropriate resource limits

### Research
- Prioritize quality over speed
- Use larger models and more retrieval
- Higher memory limits for complex models

## Troubleshooting

If you encounter issues with any configuration:

1. **Check system requirements** (GPU availability, memory)
2. **Validate YAML syntax** using a YAML linter
3. **Review logs** for specific error messages
4. **Start with simpler configurations** and gradually add complexity
5. **Use the development configuration** for debugging

For more detailed information, see the [YAML Configuration Guide](../YAML_CONFIGURATION_GUIDE.md).