# MLX OpenAI API Server - CLI

A beautiful command-line interface for managing MLX models and testing the MLX OpenAI API Server.

## 🚀 Quick Start

```bash
# Install dependencies
uv sync

# Show help
uv run mlx-server --help

# Start interactive REPL
uv run mlx-server repl
```

## 📋 Available Commands

### Basic Commands

```bash
# Show server status
uv run mlx-server status

# List all available models
uv run mlx-server list

# Validate a specific model
uv run mlx-server validate <model_name>

# Show configuration
uv run mlx-server config

# Show statistics
uv run mlx-server stats
```

### Model Management

```bash
# Load a model into memory
uv run mlx-server load <model_name>

# Unload a model from memory
uv run mlx-server unload <model_name>

# Chat with a loaded model
uv run mlx-server chat "Hello, how are you?"

# Start interactive chat mode
uv run mlx-server chat --interactive
```

### Interactive REPL

```bash
# Start interactive mode
uv run mlx-server repl
```

## 🎮 Interactive REPL

The REPL provides an interactive environment where models stay loaded in memory between commands.

### REPL Commands

- `help` - Show available commands
- `status` - Show current server status
- `list` - List all available models
- `load <model>` - Load a model into memory
- `load` - Interactive model selection
- `unload <model>` - Unload a model from memory
- `validate <model>` - Validate a specific model
- `stats` - Show model manager statistics
- `config` - Show current configuration
- `chat <message>` - Send a message to loaded model
- `chat` - Interactive chat mode
- `clear` - Clear the screen
- `quit` - Exit the REPL

### REPL Example Session

```
mlx-server> help
mlx-server> status
mlx-server> list
mlx-server> load WhiteRabbitNeo-V3-7B
mlx-server> status
mlx-server> chat "Hello! Can you tell me a joke?"
mlx-server> chat
You> What's 2+2?
You> quit
mlx-server> unload WhiteRabbitNeo-V3-7B
mlx-server> quit
```

## 🎨 Features

- **Beautiful UI**: Rich terminal interface with colors, tables, and progress indicators
- **Full-Length Responses**: No arbitrary token limits - responses can be up to 100,000 tokens by default
- **Configurable Generation**: Support for temperature, top_p, and other generation parameters
- **Model Persistence**: Models stay loaded in REPL mode for efficient testing
- **Real-time Status**: Live memory usage and model status tracking
- **Validation**: Comprehensive model validation with detailed error reporting
- **Statistics**: Performance metrics and operation tracking
- **Configuration**: Environment variable and file-based configuration support
- **Chat Interface**: Interactive chat with performance metrics tracking

## 🔧 Configuration

The CLI uses the same configuration system as the main server:

- **Environment Variables**: `MLX_MODELS_DIRECTORY`, `MLX_MAX_MODELS_IN_MEMORY`, etc.
- **Configuration Files**: YAML, TOML, or JSON files
- **Defaults**: Sensible defaults for all settings

## 📊 Model Information

The CLI displays comprehensive model information:

- **Model Type**: Architecture (llama, qwen2, glm4_moe, etc.)
- **Parameters**: Estimated parameter count
- **Context Length**: Maximum context window
- **Validation Status**: Model file integrity
- **Memory Usage**: Real-time memory consumption
- **Load Status**: Whether model is currently loaded

## 💬 Chat Performance Metrics

When using the chat functionality, you get detailed performance metrics:

- **Time to first response**: How quickly the model starts generating
- **Total time**: Complete request duration
- **Tokens per second**: Generation speed
- **Input tokens**: Number of tokens in your message
- **Output tokens**: Number of tokens in the response
- **Total tokens**: Combined input and output tokens
- **Memory usage**: Current memory consumption
- **Memory peak**: Peak memory usage for the model

## 🚀 Examples

### Basic Usage

```bash
# Check what models are available
uv run mlx-server list

# Validate a large model before loading
uv run mlx-server validate GLM-4.5-4bit

# Load a smaller model for testing
uv run mlx-server load WhiteRabbitNeo-V3-7B

# Check memory usage
uv run mlx-server status

# Unload when done
uv run mlx-server unload WhiteRabbitNeo-V3-7B
```

### Interactive Development

```bash
# Start REPL for development
uv run mlx-server repl

# In the REPL:
mlx-server> load WhiteRabbitNeo-V3-7B
mlx-server> status
mlx-server> # Model stays loaded for testing
mlx-server> chat "Hello! How are you today?"
mlx-server> # See performance metrics
mlx-server> chat
You> What's the weather like?
You> Tell me a joke
You> quit
mlx-server> load deepseek-coder-6.7b-instruct
mlx-server> # Now have 2 models loaded
mlx-server> stats
mlx-server> unload WhiteRabbitNeo-V3-7B
mlx-server> quit
```

### Configuration Testing

```bash
# Test with different configuration
MLX_MAX_MODELS_IN_MEMORY=5 uv run mlx-server config

# Test with custom models directory
MLX_MODELS_DIRECTORY=/path/to/models uv run mlx-server list
```

## 🎯 Use Cases

- **Model Testing**: Quickly test different models without restarting
- **Development**: Interactive development and debugging
- **Performance Testing**: Monitor memory usage and load times
- **Configuration**: Validate and test configuration settings
- **Model Management**: Efficiently manage multiple models
- **Chat Testing**: Test model responses with detailed performance metrics
- **Benchmarking**: Compare model performance across different prompts

## 🔍 Troubleshooting

### Common Issues

1. **Model not found**: Check the models directory path
2. **Memory issues**: Reduce `MLX_MAX_MODELS_IN_MEMORY`
3. **Slow loading**: Large models take time to load
4. **Validation errors**: Check model file integrity

### Debug Mode

```bash
# Enable verbose logging
uv run mlx-server --verbose status

# Use custom configuration
uv run mlx-server --config config.yaml status
```

## 🎨 UI Features

- **Rich Tables**: Beautiful tabular data display
- **Progress Indicators**: Loading and unloading progress
- **Color Coding**: Status indicators and error highlighting
- **Banners**: Professional application branding
- **Interactive Prompts**: User-friendly command input

The CLI provides a professional, user-friendly interface for managing your MLX models and testing the server functionality! 