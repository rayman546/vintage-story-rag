# LM Studio Setup Guide

This guide explains how to set up LM Studio for local LLM inference with the Vintage Story RAG system.

## Prerequisites

1. **LM Studio**: Download and install from [https://lmstudio.ai/](https://lmstudio.ai/)
2. **Qwen3-4B-Instruct Model**: Recommended model for optimal performance

## Setup Steps

### 1. Install LM Studio

Download and install LM Studio for your operating system from the official website.

### 2. Download the Qwen3-4B-Instruct Model

1. Open LM Studio
2. Go to the "Discover" tab
3. Search for "Qwen3-4B-Instruct" or similar 4B parameter models
4. Download the model (approximately 2.5GB)

### 3. Start the Local Server

1. In LM Studio, go to the "Local Server" tab
2. Load the Qwen3-4B-Instruct model
3. Configure the server settings:
   - **Port**: 1234 (default)
   - **Host**: localhost
   - **API Format**: OpenAI Compatible
4. Click "Start Server"

### 4. Verify Connection

The server should be running at `http://localhost:1234/v1`

You can test the connection by running:

```bash
python cli.py "How do I make steel?" --llm
```

## Model Configuration

The system is configured with the following parameters optimized for factual question answering:

- **Temperature**: 0.7 (balanced creativity and consistency)
- **Max Tokens**: 500 (concise but complete answers)
- **Top-p**: 0.8 (focused but diverse responses)

## Troubleshooting

### Common Issues

1. **"No models loaded" error**:
   - Ensure a model is loaded in LM Studio
   - Check that the server is running

2. **Connection refused**:
   - Verify LM Studio is running on port 1234
   - Check firewall settings

3. **Slow responses**:
   - Consider using a smaller model (3B parameters or less)
   - Ensure sufficient RAM (8GB+ recommended)

### Error Handling

The system includes graceful error handling:

- If LM Studio is unavailable, the system falls back to showing retrieved context
- Connection issues are logged with helpful error messages
- The CLI continues to work in retrieval-only mode

## Alternative Models

While Qwen3-4B-Instruct is recommended, you can use other models by:

1. Loading a different model in LM Studio
2. Updating the model name in the CLI:
   ```bash
   python cli.py "query" --llm --model "your-model-name"
   ```

### Recommended Alternatives

- **Llama-3.2-3B-Instruct**: Good balance of speed and quality
- **Phi-3-mini**: Very fast, good for simple queries
- **Mistral-7B-Instruct**: Higher quality but requires more resources

## Performance Tips

1. **Hardware Requirements**:
   - Minimum: 8GB RAM
   - Recommended: 16GB RAM
   - GPU acceleration optional but helpful

2. **Model Selection**:
   - 3-4B models: Best balance for most users
   - 7B+ models: Better quality but slower
   - Quantized models: Faster inference, slightly lower quality

3. **System Optimization**:
   - Close unnecessary applications
   - Use SSD storage for model files
   - Consider GPU acceleration for larger models