# Design Document

## Overview

This design implements a flexible model configuration system for the Vintage Story RAG system, allowing users to dynamically configure embedding models, reranking models, and response generation models. The system will provide multiple configuration interfaces (CLI, environment variables, config files) with intelligent performance warnings and graceful fallback mechanisms.

## Architecture

### Configuration Hierarchy

The system will implement a hierarchical configuration approach with the following precedence order:

1. **CLI Arguments** (highest priority)
2. **Environment Variables** 
3. **Configuration Files**
4. **Default Values** (lowest priority)

### Core Components

#### 1. ModelConfiguration Class

A centralized configuration management class that handles model specifications and validation:

```python
@dataclass
class ModelConfiguration:
    # Embedding model configuration
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_device: Optional[str] = None
    embedding_backend: str = "pytorch"  # pytorch, onnx, openvino
    
    # Reranking model configuration  
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"
    reranker_device: Optional[str] = None
    reranker_backend: str = "pytorch"
    
    # LM Studio configuration
    lm_studio_url: str = "http://localhost:1234/v1"
    lm_studio_model: str = "qwen3-4b-instruct"
    
    # Performance settings
    enable_performance_warnings: bool = True
    performance_target_ms: float = 100.0
```

#### 2. ModelRegistry Class

A registry that maintains metadata about available models and their characteristics:

```python
class ModelRegistry:
    def __init__(self):
        self.models = {
            "embedding": {
                "all-MiniLM-L6-v2": ModelInfo(
                    size="small", 
                    speed="fast", 
                    memory_mb=90,
                    dimensions=384
                ),
                "all-mpnet-base-v2": ModelInfo(
                    size="medium", 
                    speed="medium", 
                    memory_mb=420,
                    dimensions=768
                ),
                "all-distilroberta-v1": ModelInfo(
                    size="medium", 
                    speed="medium", 
                    memory_mb=290,
                    dimensions=768
                )
            },
            "reranker": {
                "cross-encoder/ms-marco-MiniLM-L6-v2": ModelInfo(
                    size="small", 
                    speed="fast", 
                    memory_mb=90
                ),
                "cross-encoder/ms-marco-MiniLM-L12-v2": ModelInfo(
                    size="medium", 
                    speed="medium", 
                    memory_mb=130
                )
            }
        }
```

#### 3. ConfigurationLoader Class

Handles loading and merging configuration from multiple sources:

```python
class ConfigurationLoader:
    def load_configuration(self, 
                         cli_args: Optional[Dict] = None,
                         config_file_path: Optional[str] = None) -> ModelConfiguration:
        # Load from config file
        file_config = self._load_from_file(config_file_path)
        
        # Load from environment variables
        env_config = self._load_from_environment()
        
        # Merge with CLI args taking precedence
        final_config = self._merge_configurations(
            file_config, env_config, cli_args
        )
        
        return ModelConfiguration(**final_config)
```

#### 4. ModelValidator Class

Validates model configurations and provides warnings:

```python
class ModelValidator:
    def validate_configuration(self, config: ModelConfiguration) -> ValidationResult:
        result = ValidationResult()
        
        # Check model availability
        self._validate_model_availability(config, result)
        
        # Check performance implications
        self._check_performance_warnings(config, result)
        
        # Check compatibility
        self._validate_compatibility(config, result)
        
        return result
```

## Components and Interfaces

### 1. Configuration File Format

Support for YAML configuration files with the following structure:

```yaml
# model_config.yaml
models:
  embedding:
    name: "all-MiniLM-L6-v2"
    device: "auto"  # auto, cpu, cuda
    backend: "pytorch"  # pytorch, onnx, openvino
    
  reranker:
    name: "cross-encoder/ms-marco-MiniLM-L6-v2"
    device: "auto"
    backend: "pytorch"
    
  generation:
    lm_studio_url: "http://localhost:1234/v1"
    model_name: "qwen3-4b-instruct"

performance:
  enable_warnings: true
  target_latency_ms: 100
  memory_limit_mb: 4096
```

### 2. Environment Variables

Support for environment variable configuration:

```bash
# Embedding model configuration
VINTAGE_STORY_EMBEDDING_MODEL="all-mpnet-base-v2"
VINTAGE_STORY_EMBEDDING_DEVICE="cuda"
VINTAGE_STORY_EMBEDDING_BACKEND="pytorch"

# Reranker model configuration
VINTAGE_STORY_RERANKER_MODEL="cross-encoder/ms-marco-MiniLM-L12-v2"
VINTAGE_STORY_RERANKER_DEVICE="cuda"
VINTAGE_STORY_RERANKER_BACKEND="pytorch"

# LM Studio configuration
VINTAGE_STORY_LM_STUDIO_URL="http://localhost:1234/v1"
VINTAGE_STORY_LM_STUDIO_MODEL="llama-3-8b-instruct"

# Performance settings
VINTAGE_STORY_PERFORMANCE_WARNINGS="true"
VINTAGE_STORY_PERFORMANCE_TARGET_MS="100"
```

### 3. CLI Interface Extensions

Extend existing CLI with model configuration options:

```bash
# Embedding model options
python cli.py "How do I make steel?" \
  --embedding-model "all-mpnet-base-v2" \
  --embedding-device "cuda" \
  --embedding-backend "pytorch"

# Reranker model options  
python cli.py "How do I make steel?" \
  --reranker-model "cross-encoder/ms-marco-MiniLM-L12-v2" \
  --reranker-device "cuda"

# LM Studio options
python cli.py "How do I make steel?" \
  --lm-studio-model "llama-3-8b-instruct" \
  --lm-studio-url "http://localhost:1234/v1"

# Configuration file
python cli.py "How do I make steel?" \
  --config-file "model_config.yaml"

# List available models
python cli.py --list-models
python cli.py --list-models --type embedding
python cli.py --list-models --type reranker
```

### 4. Web API Extensions

Extend FastAPI endpoints to support model configuration:

```python
class ModelConfigRequest(BaseModel):
    embedding_model: Optional[str] = None
    reranker_model: Optional[str] = None
    lm_studio_model: Optional[str] = None

@app.post("/api/configure-models")
async def configure_models(request: ModelConfigRequest):
    # Validate and apply new model configuration
    pass

@app.get("/api/models/available")
async def list_available_models(model_type: Optional[str] = None):
    # Return available models with metadata
    pass

@app.get("/api/models/current")
async def get_current_configuration():
    # Return current model configuration
    pass
```

## Data Models

### ModelInfo Class

```python
@dataclass
class ModelInfo:
    name: str
    size: str  # "small", "medium", "large"
    speed: str  # "fast", "medium", "slow"
    memory_mb: int
    dimensions: Optional[int] = None  # For embedding models
    description: str = ""
    recommended_use_cases: List[str] = field(default_factory=list)
    performance_notes: List[str] = field(default_factory=list)
```

### ValidationResult Class

```python
@dataclass
class ValidationResult:
    is_valid: bool = True
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    performance_warnings: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)
```

### PerformanceProfile Class

```python
@dataclass
class PerformanceProfile:
    estimated_latency_ms: float
    estimated_memory_mb: int
    quality_score: float  # 0.0 to 1.0
    compatibility_score: float  # 0.0 to 1.0
    overall_score: float  # 0.0 to 1.0
```

## Error Handling

### Graceful Degradation Strategy

1. **Model Loading Failures**: Fall back to default models with appropriate logging
2. **Configuration File Errors**: Log warnings and use environment/CLI configuration
3. **Invalid Model Names**: Suggest similar valid model names using fuzzy matching
4. **Resource Constraints**: Automatically suggest lighter models when memory/performance limits are exceeded

### Error Recovery Mechanisms

```python
class ModelLoadingStrategy:
    def load_with_fallback(self, primary_model: str, fallback_models: List[str]) -> Any:
        for model_name in [primary_model] + fallback_models:
            try:
                return self._load_model(model_name)
            except Exception as e:
                logger.warning(f"Failed to load {model_name}: {e}")
                continue
        raise RuntimeError("All model loading attempts failed")
```

## Testing Strategy

### Unit Tests

1. **Configuration Loading Tests**
   - Test configuration hierarchy precedence
   - Test environment variable parsing
   - Test YAML file parsing
   - Test CLI argument parsing

2. **Model Validation Tests**
   - Test model availability checking
   - Test performance warning generation
   - Test compatibility validation

3. **Model Loading Tests**
   - Test successful model loading
   - Test fallback mechanisms
   - Test error handling

### Integration Tests

1. **End-to-End Configuration Tests**
   - Test complete configuration workflow
   - Test model switching during runtime
   - Test performance impact measurement

2. **API Integration Tests**
   - Test model configuration via API
   - Test model listing endpoints
   - Test configuration persistence

### Performance Tests

1. **Latency Impact Tests**
   - Measure latency impact of different model combinations
   - Test performance warning accuracy
   - Validate 100ms target achievement rates

2. **Memory Usage Tests**
   - Measure memory usage of different model combinations
   - Test memory warning thresholds
   - Validate resource constraint handling

## Performance Considerations

### Model Loading Optimization

1. **Lazy Loading**: Load models only when needed
2. **Model Caching**: Cache loaded models to avoid reloading
3. **Background Loading**: Load alternative models in background for faster switching

### Memory Management

1. **Model Unloading**: Unload unused models to free memory
2. **Memory Monitoring**: Track memory usage and warn when limits are approached
3. **Garbage Collection**: Explicit cleanup of model resources

### Performance Monitoring Integration

Integrate with existing PerformanceMonitor to track:
- Model loading times
- Memory usage per model
- Query latency by model combination
- Model switching overhead

## Security Considerations

1. **Configuration File Validation**: Validate YAML files to prevent injection attacks
2. **Model Path Validation**: Ensure model paths are within allowed directories
3. **URL Validation**: Validate LM Studio URLs to prevent SSRF attacks
4. **Resource Limits**: Enforce memory and CPU limits to prevent DoS

## Migration Strategy

### Phase 1: Core Infrastructure
- Implement ModelConfiguration and ConfigurationLoader classes
- Add basic CLI support for model configuration
- Implement model registry with essential models

### Phase 2: Advanced Features
- Add YAML configuration file support
- Implement performance warnings and validation
- Add model listing and recommendation features

### Phase 3: API Integration
- Extend FastAPI with model configuration endpoints
- Add runtime model switching capabilities
- Implement configuration persistence

### Backward Compatibility

Ensure existing code continues to work by:
- Maintaining current default model configurations
- Supporting existing CLI arguments
- Preserving existing environment variable names
- Providing migration warnings for deprecated configurations