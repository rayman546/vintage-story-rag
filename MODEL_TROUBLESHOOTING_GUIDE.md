# Model Configuration Troubleshooting Guide

This guide provides solutions for common model configuration issues.

## Common Issues and Solutions

### Model Not Found

**Symptoms:**
- No such file or directory
- Repository not found
- Model not found
- 404 Client Error

**Solutions:**
- Verify the model name is correct
- Check if the model is available on Hugging Face
- Try downloading the model manually first
- Use a fallback model from the registry

### Memory Error

**Symptoms:**
- CUDA out of memory
- RuntimeError: out of memory
- MemoryError
- Cannot allocate memory

**Solutions:**
- Switch to a smaller model
- Use CPU instead of GPU
- Reduce batch size
- Clear GPU cache with torch.cuda.empty_cache()

### Device Error

**Symptoms:**
- CUDA driver version is insufficient
- No CUDA-capable device
- device not found
- Invalid device

**Solutions:**
- Update CUDA drivers
- Use CPU device instead
- Check GPU availability with torch.cuda.is_available()
- Verify device index is valid

### Backend Error

**Symptoms:**
- No module named 'onnxruntime'
- No module named 'optimum'
- Backend not supported
- ONNX model not found

**Solutions:**
- Install required backend: pip install onnxruntime
- Install optimum for OpenVINO: pip install optimum[intel]
- Use PyTorch backend as fallback
- Check if model supports the requested backend

### Lm Studio Error

**Symptoms:**
- Connection refused
- Connection timeout
- HTTP 503
- Model not loaded

**Solutions:**
- Start LM Studio application
- Load a model in LM Studio
- Check LM Studio is running on correct port
- Verify firewall settings

## Model-Specific Guidance

### Embedding Models
- **Recommended**: all-MiniLM-L6-v2 (fast, reliable)
- **High Quality**: all-mpnet-base-v2 (slower, better quality)
- **Memory Issues**: Use all-MiniLM-L6-v2 or switch to CPU

### Reranking Models
- **Recommended**: cross-encoder/ms-marco-MiniLM-L6-v2
- **High Quality**: cross-encoder/ms-marco-MiniLM-L12-v2
- **Performance Issues**: Disable reranking or use smaller model

### Generation Models (LM Studio)
- **Connection Issues**: Ensure LM Studio is running on port 1234
- **Model Loading**: Load model in LM Studio interface first
- **Performance**: Use smaller models (4B parameters or less)

## System Requirements

### Minimum Requirements
- **RAM**: 4GB available memory
- **Storage**: 2GB free space for models
- **Python**: 3.8 or higher

### Recommended Requirements
- **RAM**: 8GB+ available memory
- **GPU**: NVIDIA GPU with 4GB+ VRAM (optional)
- **Storage**: 10GB+ free space

## Diagnostic Commands

### Check System Resources
```python
import psutil
print(f'Available RAM: {psutil.virtual_memory().available // (1024**3)}GB')
print(f'Free disk space: {psutil.disk_usage("/").free // (1024**3)}GB')
```

### Check GPU Availability
```python
import torch
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU count: {torch.cuda.device_count()}')
    print(f'GPU memory: {torch.cuda.get_device_properties(0).total_memory // (1024**3)}GB')
```

### Test LM Studio Connection
```bash
curl http://localhost:1234/v1/models
```

## Current Error Statistics

- **Total Errors**: 5
- **Success Rate**: 33.33%
- **Recovery Rate**: 0.0%

### Most Common Errors
- **model_load_failed**: 3 occurrences
- **model_not_found**: 1 occurrences
- **memory_insufficient**: 1 occurrences

## Getting Help

If you continue to experience issues:
1. Check the application logs for detailed error messages
2. Try the diagnostic commands above
3. Use fallback models when available
4. Consider reducing model complexity or switching to CPU
