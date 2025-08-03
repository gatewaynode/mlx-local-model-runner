# Design Document

## Overview

The MLX OpenAI Server is a local API server that provides OpenAI-compatible endpoints for running Large Language Models using Apple's MLX framework on Apple Silicon. The system consists of three main components: a FastAPI-based HTTP server, a CLI interface built with Click, and a model management system that handles loading/unloading MLX models from local storage.

The architecture prioritizes developer experience with features like real-time performance monitoring (tokens/second), colored verbose output, and an interactive REPL for direct model interaction. The server maintains compatibility with existing OpenAI client libraries while providing enhanced local development features.

## Architecture

### High-Level Architecture

```mermaid
graph TB
    CLI[Click CLI Interface] --> Server[FastAPI Server]
    CLI --> ModelManager[Model Manager]
    CLI --> REPL[Interactive REPL]
    
    Server --> ModelManager
    Server --> APIHandler[OpenAI API Handler]
    
    ModelManager --> MLX[MLX Framework]
    ModelManager --> Storage[Local Model Storage]
    
    APIHandler --> ResponseFormatter[Response Formatter]
    
    External[External Tools] --> Server
    
    subgraph "Performance Monitoring"
        TokenCounter[Token Counter]
        MetricsCollector[Metrics Collector]
    end
    
    ModelManager --> TokenCounter
    Server --> MetricsCollector
```

### Component Interaction Flow

1. **CLI Commands**: User interacts through Click-based CLI commands
2. **Model Management**: Models are loaded/unloaded from local storage into MLX
3. **API Server**: FastAPI serves OpenAI-compatible endpoints
4. **Request Processing**: Incoming requests are validated and routed to loaded models
5. **Response Generation**: MLX generates responses with real-time token counting
6. **Output Formatting**: Responses are formatted for OpenAI compatibility

## Components and Interfaces

### 1. CLI Interface (`cli.py`)

**Purpose**: Primary user interface using Click framework

**Key Classes**:
- `MLXServerCLI`: Main CLI application class
- `ColoredOutput`: Handles colored terminal output

**Command Groups**:
- `server`: Start/stop/status server operations
- `model`: Load/unload/list model operations  
- `chat`: Interactive REPL and direct chat commands

**Interface**:
```python
@click.group()
class MLXServerCLI:
    pass

@cli.group()
def server():
    """Server management commands"""
    pass

@cli.group() 
def model():
    """Model management commands"""
    pass

@cli.group()
def chat():
    """Chat and REPL commands"""
    pass
```

### 2. Model Manager (`model_manager.py`)

**Purpose**: Handles MLX model lifecycle and memory management

**Key Classes**:
- `ModelManager`: Core model management functionality
- `ModelInfo`: Model metadata and status tracking
- `PerformanceTracker`: Real-time performance monitoring

**Interface**:
```python
class ModelManager:
    def load_model(self, model_path: str) -> ModelInfo
    def unload_model(self, model_id: str) -> bool
    def list_models(self) -> List[ModelInfo]
    def get_loaded_model(self, model_id: str) -> Optional[MLXModel]
    def generate_response(self, model_id: str, messages: List[Dict]) -> Iterator[str]
```

### 3. API Server (`server.py`)

**Purpose**: FastAPI-based OpenAI-compatible HTTP server

**Key Classes**:
- `MLXOpenAIServer`: Main FastAPI application
- `ChatCompletionHandler`: Handles chat completion requests
- `RequestValidator`: Validates incoming requests

**Endpoints**:
- `POST /v1/chat/completions`: Chat completion endpoint
- `GET /v1/models`: List available models
- `GET /health`: Health check endpoint

### 4. REPL Interface (`repl.py`)

**Purpose**: Interactive chat interface for direct model interaction

**Key Classes**:
- `ChatREPL`: Interactive chat session manager
- `ConversationHistory`: Maintains chat context
- `InputHandler`: Handles multi-line input and commands

### 5. Output Formatting (`output.py`)

**Purpose**: Colored terminal output and message formatting

**Key Classes**:
- `ColorScheme`: Defines color codes for different message types
- `MessageFormatter`: Formats different types of output
- `VerboseLogger`: Handles detailed logging output

**Color Coding**:
- Tool messages: Blue
- LLM responses: Green  
- System messages: Yellow
- Developer messages: Cyan
- Error messages: Red

## Data Models

### ModelInfo
```python
@dataclass
class ModelInfo:
    id: str
    path: str
    status: ModelStatus  # LOADED, UNLOADED, LOADING, ERROR
    memory_usage: Optional[int]
    load_time: Optional[datetime]
    metadata: Dict[str, Any]
```

### ChatMessage
```python
@dataclass
class ChatMessage:
    role: str  # system, user, assistant
    content: str
    timestamp: datetime
```

### PerformanceMetrics
```python
@dataclass
class PerformanceMetrics:
    tokens_per_second: float
    total_tokens: int
    processing_time: float
    memory_usage: int
    model_id: str
```

### OpenAI API Models

Following OpenAI API specification for compatibility:

```python
class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[Dict[str, str]]
    stream: bool = False
    max_tokens: Optional[int] = None
    temperature: Optional[float] = None

class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[Dict]
    usage: Dict[str, int]
```

## Error Handling

### Error Categories

1. **Model Errors**:
   - Model not found locally
   - MLX compatibility issues
   - Memory allocation failures
   - Model loading timeouts

2. **API Errors**:
   - Invalid request format
   - Model not loaded
   - Rate limiting (if implemented)
   - Server unavailable

3. **System Errors**:
   - MLX framework not available
   - Insufficient system resources
   - File system access issues

### Error Response Format

All errors follow OpenAI API error format:
```python
{
    "error": {
        "message": "Model not found",
        "type": "invalid_request_error",
        "code": "model_not_found"
    }
}
```

### Graceful Degradation

- If MLX is unavailable, provide clear installation instructions
- If models fail to load, suggest alternative models or troubleshooting steps
- If memory is insufficient, recommend model unloading or smaller models

## Testing Strategy

### Unit Testing

1. **Model Manager Tests**:
   - Model loading/unloading functionality
   - Performance metrics calculation
   - Error handling for invalid models

2. **API Server Tests**:
   - OpenAI API compatibility
   - Request validation
   - Response formatting

3. **CLI Tests**:
   - Command parsing and execution
   - Output formatting and colors
   - Error message display

### Integration Testing

1. **End-to-End API Tests**:
   - Full request/response cycle
   - Streaming response handling
   - Multiple concurrent requests

2. **CLI Integration Tests**:
   - Server startup/shutdown via CLI
   - Model management workflows
   - REPL functionality

### Performance Testing

1. **Token Generation Speed**:
   - Measure tokens per second across different models
   - Memory usage during generation
   - Concurrent request handling

2. **Resource Management**:
   - Model loading/unloading performance
   - Memory cleanup verification
   - System resource monitoring

### Testing Tools

- **pytest**: Primary testing framework
- **httpx**: For API endpoint testing
- **click.testing**: For CLI command testing
- **pytest-asyncio**: For async functionality testing

### Test Data

- Sample Hugging Face models for testing (small models for CI)
- OpenAI API request/response examples
- Performance benchmarking datasets