# Model Compatibility Matrix

This document provides comprehensive compatibility information for different model combinations in the Vintage Story RAG system, including supported models, hardware requirements, and known compatibility issues.

## Overview

The Model Compatibility Validator ensures that your chosen model configuration will work correctly with your hardware, existing vector stores, and system resources. It checks for:

- **Vector Store Compatibility**: Ensures embedding models match existing vector store dimensions
- **Dimension Compatibility**: Validates embedding dimensions and provides optimization suggestions
- **Backend Compatibility**: Verifies that PyTorch, ONNX, or OpenVINO backends are available
- **Hardware Compatibility**: Checks CPU/GPU requirements and memory availability
- **Model Combination Compatibility**: Validates that model combinations work well together

## Supported Models

### Embedding Models

| Model Name | Dimensions | Memory (MB) | Speed | Backend Support | Description |
|------------|------------|-------------|-------|-----------------|-------------|
| **all-MiniLM-L6-v2** | 384 | 90 | Fast | PyTorch, ONNX, OpenVINO | Balanced performance and efficiency |
| **all-mpnet-base-v2** | 768 | 420 | Medium | PyTorch, ONNX, OpenVINO | High-quality embeddings |
| **all-distilroberta-v1** | 768 | 290 | Medium | PyTorch, ONNX, OpenVINO | RoBERTa-based with longer sequence support |

#### Embedding Model Characteristics

- **384D Models**: Excellent balance of quality and performance, suitable for most use cases
- **768D Models**: Higher quality embeddings, require more memory and compute
- **Small Models (≤100MB)**: Fast loading, low memory usage, good for resource-constrained environments
- **Medium Models (100-500MB)**: Better quality, moderate resource requirements

### Reranker Models

| Model Name | Memory (MB) | Speed | Backend Support | Description |
|------------|-------------|-------|-----------------|-------------|
| **cross-encoder/ms-marco-MiniLM-L6-v2** | 90 | Fast | PyTorch, ONNX, OpenVINO | Fast reranking for real-time applications |
| **cross-encoder/ms-marco-MiniLM-L12-v2** | 130 | Medium | PyTorch, ONNX, OpenVINO | Higher quality reranking with 12 layers |

#### Reranker Model Characteristics

- **L6 Models**: 6 transformer layers, faster inference, good baseline performance
- **L12 Models**: 12 transformer layers, better quality, higher latency
- **MS MARCO Trained**: Optimized for passage ranking tasks

### Generation Models (LM Studio)

| Model Name | Parameters | Memory (MB) | Speed | Description |
|------------|------------|-------------|-------|-------------|
| **qwen3-4b-instruct** | 4B | 2500 | Medium | Instruction-tuned model for Q&A |

## Backend Compatibility

### PyTorch Backend
- **Availability**: Default backend, should always be available
- **Performance**: Good baseline performance on both CPU and GPU
- **Memory**: Standard memory usage
- **Compatibility**: Works with all models
- **Recommended For**: Development, testing, GPU inference

### ONNX Backend
- **Requirements**: `onnxruntime` or `onnxruntime-gpu`
- **Performance**: Optimized for production, better CPU performance
- **Memory**: Lower memory usage than PyTorch
- **Compatibility**: Most models supported, some may need conversion
- **Recommended For**: Production deployment, CPU-only systems

### OpenVINO Backend
- **Requirements**: `optimum[intel]` package
- **Performance**: Optimized for Intel hardware (CPU and GPU)
- **Memory**: Efficient memory usage
- **Compatibility**: Intel-optimized models
- **Recommended For**: Intel hardware, edge deployment

## Hardware Compatibility

### CPU Requirements

| Configuration | Minimum | Recommended | Notes |
|---------------|---------|-------------|-------|
| **Cores** | 4 physical | 8+ physical | More cores improve parallel processing |
| **Memory** | 4GB | 8GB+ | Depends on model combination |
| **Architecture** | x86_64 | x86_64 with AVX2 | AVX2 improves performance |

#### CPU-Specific Optimizations
- **Intel CPUs**: Consider OpenVINO backend for optimization
- **AMD CPUs**: PyTorch and ONNX work well
- **ARM CPUs**: Limited support, PyTorch recommended

### GPU Requirements

| GPU Type | Memory | Compute Capability | Backend Support |
|----------|--------|-------------------|-----------------|
| **NVIDIA** | 2GB+ | 6.0+ | PyTorch (CUDA), ONNX (CUDA) |
| **AMD** | 4GB+ | - | Limited support |
| **Intel** | 4GB+ | - | OpenVINO |

#### GPU Memory Requirements by Model Size
- **Small Models**: 1-2GB VRAM
- **Medium Models**: 2-4GB VRAM
- **Large Models**: 4GB+ VRAM

### Memory Requirements

| Model Combination | Total Memory | Available Memory Needed | Notes |
|-------------------|--------------|-------------------------|-------|
| **Small + Small** | ~200MB | 2GB+ | Minimal resource usage |
| **Medium + Medium** | ~600MB | 4GB+ | Balanced quality/performance |
| **Large + Large** | ~1GB+ | 8GB+ | High quality, high resources |

## Recommended Combinations

### 1. Fast and Efficient (Default)
```yaml
embedding_model: "all-MiniLM-L6-v2"
reranker_model: "cross-encoder/ms-marco-MiniLM-L6-v2"
backend: "pytorch"
```
- **Use Case**: General purpose, real-time applications
- **Memory**: ~180MB total
- **Latency**: ~25ms combined
- **Quality**: Good for most applications

### 2. High Quality
```yaml
embedding_model: "all-mpnet-base-v2"
reranker_model: "cross-encoder/ms-marco-MiniLM-L12-v2"
backend: "pytorch"
```
- **Use Case**: Accuracy-focused applications, research
- **Memory**: ~550MB total
- **Latency**: ~50ms combined
- **Quality**: High accuracy, better semantic understanding

### 3. Production Optimized
```yaml
embedding_model: "all-MiniLM-L6-v2"
reranker_model: "cross-encoder/ms-marco-MiniLM-L6-v2"
backend: "onnx"
```
- **Use Case**: Production deployment, CPU-only systems
- **Memory**: ~150MB total (optimized)
- **Latency**: ~20ms combined (optimized)
- **Quality**: Good with better performance

### 4. Intel Optimized
```yaml
embedding_model: "all-MiniLM-L6-v2"
reranker_model: "cross-encoder/ms-marco-MiniLM-L6-v2"
backend: "openvino"
```
- **Use Case**: Intel hardware, edge deployment
- **Memory**: ~120MB total (highly optimized)
- **Latency**: ~15ms combined (Intel optimized)
- **Quality**: Good with Intel-specific optimizations

## Vector Store Compatibility

### Dimension Compatibility

| Embedding Model | Dimensions | Compatible Vector Stores | Migration Required |
|-----------------|------------|-------------------------|-------------------|
| **all-MiniLM-L6-v2** | 384 | ChromaDB (384D) | No |
| **all-mpnet-base-v2** | 768 | ChromaDB (768D) | Yes, if switching from 384D |
| **all-distilroberta-v1** | 768 | ChromaDB (768D) | Yes, if switching from 384D |

### Migration Guidelines

#### Switching Between Same-Dimension Models
- **384D → 384D**: No migration required, but re-ingestion recommended for optimal performance
- **768D → 768D**: No migration required, but re-ingestion recommended for optimal performance

#### Switching Between Different-Dimension Models
- **384D → 768D**: Full re-ingestion required
- **768D → 384D**: Full re-ingestion required
- **Any → Different**: Vector store must be recreated

### Vector Store Analysis
The compatibility validator can analyze existing ChromaDB vector stores to determine:
- Embedding dimensions
- Number of stored vectors
- Model used for creation (if metadata available)
- Compatibility with new model configurations

## Compatibility Issues and Resolutions

### Common Issues

#### 1. Dimension Mismatch
**Issue**: Embedding model dimensions don't match existing vector store
```
Dimension mismatch: Vector store has 768 dimensions, but model produces 384 dimensions
```
**Resolution**:
- Use a model with matching dimensions
- Re-ingest data with the new model
- Create a new vector store

#### 2. Backend Not Available
**Issue**: Requested backend is not installed
```
ONNX Runtime not available but required for embedding model
```
**Resolution**:
- Install required backend: `pip install onnxruntime`
- Use alternative backend (PyTorch)
- Check installation documentation

#### 3. Insufficient Memory
**Issue**: System doesn't have enough memory for model combination
```
Insufficient memory: Models require ~600MB, but only 400MB available
```
**Resolution**:
- Use smaller models
- Close other applications
- Upgrade system memory
- Use ONNX backend for lower memory usage

#### 4. CUDA Not Available
**Issue**: GPU requested but CUDA not available
```
CUDA device requested but CUDA is not available
```
**Resolution**:
- Install CUDA drivers
- Use CPU device instead
- Check GPU compatibility

### Performance Warnings

#### High Memory Usage
```
Combined model memory usage (600MB) is significant
```
**Recommendations**:
- Monitor system performance
- Consider smaller models if performance issues occur
- Use ONNX backend for memory optimization

#### Slow Performance
```
Combined model latency (150ms) may exceed target (100ms)
```
**Recommendations**:
- Use faster models (MiniLM-L6 variants)
- Enable GPU acceleration
- Use ONNX backend for CPU optimization
- Consider OpenVINO for Intel hardware

## Hardware-Specific Recommendations

### CPU-Only Systems
1. **Use ONNX backend** for better CPU performance
2. **Choose smaller models** to reduce memory usage
3. **Enable multi-threading** if available
4. **Consider OpenVINO** for Intel CPUs

### GPU Systems
1. **Use PyTorch backend** with CUDA
2. **Larger models are feasible** with GPU acceleration
3. **Monitor GPU memory usage**
4. **Consider mixed precision** for memory optimization

### Memory-Constrained Systems
1. **Use smallest model combination**
2. **Enable ONNX optimization**
3. **Monitor memory usage**
4. **Consider model quantization**

### High-Performance Systems
1. **Use highest quality models**
2. **Enable GPU acceleration**
3. **Consider model parallelization**
4. **Optimize for throughput**

## Validation Process

The compatibility validator performs these checks:

1. **Model Availability**: Verifies models can be loaded
2. **Vector Store Analysis**: Checks existing vector stores for compatibility
3. **Dimension Validation**: Ensures dimension compatibility
4. **Backend Verification**: Confirms backend availability
5. **Hardware Assessment**: Validates hardware requirements
6. **Memory Estimation**: Calculates memory requirements
7. **Performance Prediction**: Estimates latency and throughput
8. **Recommendation Generation**: Provides optimization suggestions

## Usage Examples

### Basic Validation
```python
from model_compatibility_validator import create_compatibility_validator
from model_config import ModelConfiguration

validator = create_compatibility_validator()
config = ModelConfiguration(
    embedding_model="all-MiniLM-L6-v2",
    reranker_model="cross-encoder/ms-marco-MiniLM-L6-v2"
)

result = validator.validate_model_compatibility(config)
print(result.get_summary())
```

### Advanced Configuration
```python
config = ModelConfiguration(
    embedding_model="all-mpnet-base-v2",
    reranker_model="cross-encoder/ms-marco-MiniLM-L12-v2",
    embedding_backend=ModelBackend.ONNX,
    reranker_backend=ModelBackend.ONNX,
    embedding_device="cuda",
    reranker_device="cuda"
)

result = validator.validate_model_compatibility(config)

# Check for issues
if result.compatibility_issues:
    print("Compatibility Issues:")
    for issue in result.compatibility_issues:
        print(f"  - {issue}")

# Get recommendations
if result.recommendations:
    print("Recommendations:")
    for rec in result.recommendations:
        print(f"  - {rec}")
```

## Troubleshooting

### Model Loading Issues
1. Check internet connection for model downloads
2. Verify model names are correct
3. Ensure sufficient disk space
4. Check Hugging Face Hub access

### Backend Issues
1. Verify backend installation
2. Check version compatibility
3. Test backend availability separately
4. Review installation logs

### Hardware Issues
1. Check CUDA installation and drivers
2. Verify GPU memory availability
3. Monitor system resources
4. Test with smaller models first

### Vector Store Issues
1. Check vector store file permissions
2. Verify ChromaDB database integrity
3. Backup vector stores before model changes
4. Test with fresh vector store if issues persist

## Future Enhancements

Planned improvements to the compatibility system:

1. **Automatic Model Conversion**: Convert models between backends automatically
2. **Performance Benchmarking**: Real-time performance measurement and optimization
3. **Cloud Compatibility**: Support for cloud-based model serving
4. **Advanced Quantization**: Automatic model quantization for memory optimization
5. **Multi-GPU Support**: Validation and optimization for multi-GPU setups
6. **Custom Model Support**: Validation for user-provided custom models

## Support and Resources

- **Documentation**: See individual model documentation for detailed specifications
- **Performance Monitoring**: Use the enhanced performance monitor for real-time metrics
- **Error Handling**: Enhanced error handling provides detailed troubleshooting guidance
- **Community**: Join discussions about model compatibility and optimization

---

*This compatibility matrix is automatically generated and updated based on the current model registry and system capabilities.*