# CLI Usage Guide

## Enhanced CLI Interface for Developer Workflows

The Vintage Story RAG CLI has been enhanced with developer-focused features including performance monitoring, automation support, and benchmarking capabilities.

## Basic Usage

### Simple Query
```bash
python cli.py "How do I make steel?"
```

### Verbose Mode with Sources
```bash
python cli.py "What animals can I domesticate?" --verbose
```

### LLM Generation Mode
```bash
python cli.py "How do I mine copper ore?" --llm
```

### Fast Mode (Sub-100ms Performance)
```bash
python cli.py "How do I make steel?" --fast
```

## Performance Monitoring

### Latency Target Configuration
Set custom latency targets for performance warnings:
```bash
python cli.py "How do I make bronze?" --latency-target 0.05  # 50ms target
python cli.py "What crops can I grow?" --latency-target 0.2   # 200ms target
```

### Quiet Mode
Suppress performance warnings and status messages:
```bash
python cli.py "How do I preserve food?" --quiet
```

## Benchmarking

### Run Performance Benchmark
Test system performance with a standard set of queries:
```bash
python cli.py --benchmark
```

### Benchmark with Custom Latency Target
```bash
python cli.py --benchmark --latency-target 0.15  # 150ms target
```

### Quiet Benchmark
```bash
python cli.py --benchmark --quiet
```

## Automation Interface

### Using the ask() Function

The CLI provides a simple `ask()` function for programmatic access:

```python
from cli import ask

# Simple query
result = ask("How do I make steel?")
print(result['answer'])
print(f"Confidence: {result['confidence']}")
print(f"Response time: {result['response_time']:.3f}s")

# Fast mode for sub-100ms performance
result = ask("How do I make steel?", use_llm=False, fast_mode=True)
print(f"Fast mode: {result['response_time']:.3f}s")

# Verbose query with sources (full mode for better accuracy)
result = ask("What animals can I domesticate?", verbose=True, fast_mode=False)
for source in result['sources']:
    print(f"- {source['title']} (relevance: {source['relevance_score']:.3f})")

# Error handling
if result['error']:
    print(f"Error: {result['error']}")
```

### ask() Function Parameters

- `query` (str): Natural language query about Vintage Story
- `verbose` (bool): Include detailed source information (default: False)
- `use_llm` (bool): Generate natural language answer using LLM (default: True)
- `fast_mode` (bool): Skip reranking for sub-100ms performance (default: False)
- `vector_store_dir` (str): Directory containing vector store (default: "chroma_vs_wiki")
- `lm_studio_url` (str): LM Studio API base URL (default: "http://localhost:1234/v1")
- `model` (str): Model name for LM Studio (default: "qwen3-4b-instruct")

### ask() Function Return Value

Returns a dictionary containing:
- `answer`: Generated answer or formatted results
- `sources`: List of source articles with metadata
- `confidence`: Confidence level ("high", "medium", "low")
- `response_time`: Total processing time in seconds
- `error`: Error message if any issues occurred

## Performance Features

### Latency Monitoring
- Configurable latency targets (default: 100ms)
- Performance warnings when targets are exceeded
- Performance status indicators:
  - 🚀 Excellent: < 50% of target
  - ✅ Good: < target
  - ⚠️ Acceptable: < 2x target
  - 🐌 Slow: > 2x target

### Performance Modes
- **Default mode**: Uses reranking for better accuracy (~120ms average)
- **Fast mode**: Skips reranking for speed (~50ms average)
- **Auto fast mode**: Enabled automatically when latency target < 50ms

### Detailed Performance Breakdown
In verbose mode, see detailed timing information:
- Query expansion time
- Vector retrieval time
- Reranking time
- Result formatting time

### Benchmark Results
The benchmark provides comprehensive performance metrics:
- Success rate
- Queries meeting latency target
- Average, minimum, and maximum response times
- Overall performance assessment

## Configuration Options

### Vector Store Location
```bash
python cli.py "query" --vector-store-dir /path/to/custom/store
```

### LM Studio Configuration
```bash
python cli.py "query" --lm-studio-url http://localhost:8080/v1 --model custom-model
```

## Examples

### Developer Workflow Example
```bash
# Quick test
python cli.py "How do I make steel?" --quiet

# Detailed analysis
python cli.py "What animals can I domesticate?" --verbose --latency-target 0.05

# Performance benchmark
python cli.py --benchmark --latency-target 0.1

# Automation script
python example_automation.py
```

### Batch Processing Example
```python
from cli import ask
import time

queries = [
    "How do I make steel?",
    "What animals can I domesticate?",
    "How do I mine copper ore?"
]

total_time = 0
for query in queries:
    start = time.time()
    result = ask(query, use_llm=False)  # Fast retrieval-only mode
    query_time = time.time() - start
    total_time += query_time
    
    print(f"Query: {query}")
    print(f"Time: {query_time:.3f}s, Confidence: {result['confidence']}")
    print()

print(f"Average time: {total_time/len(queries):.3f}s")
```

## Performance Tips

1. **Use retrieval-only mode** (`use_llm=False`) for faster responses
2. **Use fast mode** (`--fast`) when speed is more important than accuracy
3. **Set appropriate latency targets** based on your use case
4. **Use quiet mode** in production scripts to reduce output
5. **Leverage the ask() function** for automation and batch processing
6. **Monitor performance** with the benchmark tool to track system health

### When to Use Fast Mode
- **Interactive queries** where speed matters more than perfect accuracy
- **Batch processing** large numbers of queries
- **Real-time applications** with strict latency requirements
- **Development/testing** when you need quick feedback

### When to Use Default Mode (Reranking)
- **Production queries** where accuracy is critical
- **Complex questions** that benefit from better result ranking
- **When you have time** for the extra ~70ms processing
- **Final answers** that users will rely on

## Troubleshooting

### Slow Performance
- Check if vector store is on fast storage (SSD recommended)
- Ensure sufficient RAM (8GB minimum, 16GB recommended)
- Consider using retrieval-only mode for faster responses
- Adjust latency targets based on your hardware capabilities

### LLM Connection Issues
- Ensure LM Studio is running on the specified URL
- Verify a model is loaded in LM Studio
- Check firewall settings for localhost connections
- Use retrieval-only mode as fallback when LLM is unavailable