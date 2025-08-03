# MLX OpenAI API Server


[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![MLX](https://img.shields.io/badge/MLX-Apple%20Silicon-green.svg)](https://github.com/ml-explore/mlx)

A local OpenAI API-compatible server using [MLX](https://github.com/ml-explore/mlx) on Apple Silicon. This server provides a drop-in replacement for OpenAI's API endpoints, allowing coding tools and applications to use local models without external API calls.

**NOTE:** *Yeah, I barely wrote any of this, Cursor was used in agent mode with my architectural directions.  I only got involved in bug hunts.  But it works for my use cases, hopefully this will work for you.*

## 🚀 Features

- **🔌 OpenAI API Compatible**: Drop-in replacement for OpenAI's API endpoints
- **🍎 Apple Silicon Optimized**: Built on MLX for native Apple Silicon performance
- **🤖 Multi-Model Support**: Load and manage multiple models simultaneously
- **📊 Real-time Monitoring**: Track token usage, memory usage, and performance metrics
- **🔒 Security First**: Built-in security guardrails with Fickling for model safety
- **💾 Intelligent Caching**: LRU cache with memory management for optimal performance
- **🛠️ Rich CLI**: Beautiful command-line interface with interactive REPL
- **📈 Full-Length Responses**: No arbitrary token limits - supports up to 100,000 token outputs per response by default
- **⚡ Fast Generation**: Optimized for speed with configurable generation parameters

## 🎯 Use Cases

- **Developer Tools**: Power coding assistants like [Gemini CLI](https://github.com/google-gemini/gemini-cli)
- **Local Development**: Test AI features without external API dependencies
- **Privacy-First AI**: Keep your data local and private
- **Cost Optimization**: Eliminate API costs for development and testing
- **Offline AI**: Work with AI models without internet connectivity

## 📋 Requirements

- **macOS**: Apple Silicon Mac (M1/M2/M3 series)
- **Python**: 3.8 or higher
- **Memory**: 8GB+ RAM (16GB+ recommended for larger models)
- **Storage**: Space for model files (typically 2-8GB per model)

## 🛠️ Installation

### Quick Start

```bash
# Clone the repository
git clone https://github.com/yourusername/mlx-openai-server.git
cd mlx-openai-server

# Install dependencies using uv (recommended)
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync

# Or using pip
pip install -e .
```

### Model Setup

1. **Create models directory**:
   ```bash
   mkdir ~/models
   ```

2. **Download models**: Place your MLX-compatible models in `~/models/`
   - Supported formats: Hugging Face models, MLX models
   - Recommended models: Mistral-7B-Instruct, CodeLlama, etc.

## 🚀 Quick Start

### Start the Server

```bash
# Development mode with auto-reload
just server-dev

# Production mode
just server
```

The server will be available at `http://localhost:8000`

### Test the API

```bash
# Test chat completion
curl -X POST "http://localhost:8000/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Mistral-7B-Instruct-v0.3-4bit",
    "messages": [{"role": "user", "content": "Hello, how are you?"}]
  }'
```

### Use the CLI

```bash
# Interactive REPL
uv run mlx-server repl

# Load a model
uv run mlx-server load Mistral-7B-Instruct-v0.3-4bit

# Chat with the model
uv run mlx-server chat "Write a Python function to sort a list"
```

## 📖 API Reference

The server implements the standard OpenAI API endpoints:

### Chat Completions
```http
POST /v1/chat/completions
```

### Text Completions
```http
POST /v1/completions
```

### Models List
```http
GET /v1/models
```

### Embeddings
```http
POST /v1/embeddings
```

### Admin Endpoints
```http
GET /admin/models
GET /admin/cache
GET /admin/stats
POST /admin/models/{model_name}/load
POST /admin/models/{model_name}/unload
```

## 🎮 CLI Commands

### Basic Commands
```bash
# Show server status
uv run mlx-server status

# List available models
uv run mlx-server list

# Validate a model
uv run mlx-server validate <model_name>

# Show configuration
uv run mlx-server config
```

### Model Management
```bash
# Load a model
uv run mlx-server load <model_name>

# Interactive model selection
uv run mlx-server load --interactive

# Unload a model
uv run mlx-server unload <model_name>

# Chat with loaded model
uv run mlx-server chat "Your message here"

# Interactive chat mode
uv run mlx-server chat --interactive
```

### Security & Analysis
```bash
# Show security status
uv run mlx-server security

# Analyze file safety
uv run mlx-server analyze <file_path>

# Decompile pickle file
uv run mlx-server decompile <file_path>

# Analyze model directory
uv run mlx-server analyze-model <model_name>
```

## ⚙️ Configuration

Configuration can be set via environment variables, config files, or command-line options.

### Environment Variables
```bash
export MLX_MODELS_DIRECTORY="~/models"
export MLX_MAX_MODELS_IN_MEMORY=3
export MLX_DEFAULT_MODEL="Mistral-7B-Instruct-v0.3-4bit"
export MLX_DEVICE="auto"
```

### Config File
Create `config.yaml`:
```yaml
model:
  models_directory: "~/models"
  max_models_in_memory: 3
  default_model: "Mistral-7B-Instruct-v0.3-4bit"
  mlx_device: "auto"

server:
  host: "0.0.0.0"
  port: 8000
  enable_cors: true
```

## 🔧 Development

### Project Structure
```
mlx_openai_server/
├── api/                    # FastAPI routes and endpoints
├── core/                   # Core business logic
├── models/                 # Data models and schemas
├── utils/                  # Utility functions
├── cli/                    # Command line interface
└── tests/                  # Test suite
```

### Development Commands
```bash
# Run tests
just test

# Run tests with coverage
just test-cov

# Lint code
just lint

# Format code
just format

# Type check
just type-check

# Run all checks
just check
```

### Adding New Models

1. **Download model** to `~/models/`
2. **Validate model**:
   ```bash
   uv run mlx-server validate <model_name>
   ```
3. **Load and test**:
   ```bash
   uv run mlx-server load <model_name>
   uv run mlx-server chat "Test message"
   ```

## 🔒 Security

The server includes built-in security features:

- **Fickling Integration**: Detects and blocks malicious pickle files
- **Model Validation**: Validates model files before loading
- **Input Sanitization**: Sanitizes all API inputs
- **Memory Monitoring**: Prevents memory-based attacks

## 📊 Performance

### Benchmarks
- **Model Loading**: ~0.5s for 7B models
- **Generation Speed**: ~90-100 tokens/second
- **Memory Usage**: ~4GB for 7B quantized models
- **Response Length**: Up to 100,000 tokens

### Optimization Tips
- Use quantized models (4-bit, 8-bit) for better performance
- Enable model caching for frequently used models
- Monitor memory usage with `uv run mlx-server stats`
- Use appropriate `max_tokens` limits for your use case

## 🤝 Contributing

We welcome contributions! Please see our [Contributing Guide](CONTRIBUTING.md) for details.

### Development Setup
```bash
# Fork and clone
git clone https://github.com/yourusername/mlx-openai-server.git
cd mlx-openai-server

# Install development dependencies
uv sync --dev

# Run tests
just test

# Make your changes and submit a PR
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE.md](LICENSE.md) file for details.

## 🙏 Acknowledgments

- [MLX](https://github.com/ml-explore/mlx) - Apple's machine learning framework
- [MLX-LM](https://github.com/ml-explore/mlx-lm) - Language models for MLX
- [FastAPI](https://fastapi.tiangolo.com/) - Modern web framework
- [Fickling](https://github.com/trailofbits/fickling) - Security analysis for pickle files

## 📞 Support

- **Issues**: [GitHub Issues](https://github.com/yourusername/mlx-openai-server/issues)
- **Discussions**: [GitHub Discussions](https://github.com/yourusername/mlx-openai-server/discussions)
- **Documentation**: [Wiki](https://github.com/yourusername/mlx-openai-server/wiki)

---

**Made with ❤️ for the Apple Silicon community**
