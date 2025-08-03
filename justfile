# MLX OpenAI API Server - Essential Commands

# Default recipe - show available commands
default:
    @just --list

# Development setup
setup:
    uv sync --dev

# Install dependencies
install:
    uv sync

# Run the CLI
cli:
    uv run mlx-server

# Start the interactive REPL
repl:
    uv run mlx-server repl

# Test REPL with interactive load
repl-test:
    echo -e "load\n4\nstatus\nquit" | uv run mlx-server repl

# Chat with loaded model
chat message:
    uv run mlx-server chat "{{message}}"

# Interactive chat mode
chat-interactive:
    uv run mlx-server chat --interactive

# Test chat functionality
chat-test:
    echo -e "load\n4\nchat Hello, how are you?\nquit" | uv run mlx-server repl

# Show cache information
cache:
    uv run mlx-server cache

# Test cache functionality
cache-test:
    echo -e "load\n4\ncache\nstatus\nquit" | uv run mlx-server repl

# Security commands
security:
    uv run mlx-server security

# Analyze file for security issues
analyze file:
    uv run mlx-server analyze {{file}}

# Interactive file analysis
analyze-interactive:
    uv run mlx-server analyze --interactive

# Decompile pickle file
decompile file:
    uv run mlx-server decompile {{file}}

# Interactive file decompilation
decompile-interactive:
    uv run mlx-server decompile --interactive

# Analyze model directory for security issues
analyze-model model:
    uv run mlx-server analyze-model {{model}}

# Test security functionality
security-test:
    echo -e "security\nanalyze-model Mistral-7B-Instruct-v0.3-4bit\nquit" | uv run mlx-server repl

# Show server status
status:
    uv run mlx-server status

# List available models
list:
    uv run mlx-server list

# Validate a specific model
validate model:
    uv run mlx-server validate {{model}}

# Load a model
load model:
    uv run mlx-server load {{model}}

# Interactive model selection
load-interactive:
    uv run mlx-server load --interactive

# Change models directory
load-dir directory:
    uv run mlx-server load --directory {{directory}}

# Unload a model
unload model:
    uv run mlx-server unload {{model}}

# Show configuration
config:
    uv run mlx-server config

# Show statistics
stats:
    uv run mlx-server stats

# Start the API server
server:
    uv run uvicorn mlx_openai_server.server:app --host 0.0.0.0 --port 8000

# Start the API server with reload
server-dev:
    uv run uvicorn mlx_openai_server.server:app --host 0.0.0.0 --port 8000 --reload

# Run tests
test:
    uv run pytest

# Run tests with coverage
test-cov:
    uv run pytest --cov=mlx_openai_server --cov-report=term

# Lint code
lint:
    uv run ruff check .

# Format code
format:
    uv run black .
    uv run isort .

# Type check
type-check:
    uv run mypy mlx_openai_server/

# Run all checks
check:
    uv run ruff check .
    uv run black . --check
    uv run isort . --check-only
    uv run mypy mlx_openai_server/

# Clean up generated files
clean:
    rm -rf .pytest_cache/
    rm -rf .mypy_cache/
    rm -rf htmlcov/
    find . -type f -name "*.pyc" -delete
    find . -type d -name "__pycache__" -delete

# Quick model test (load, check status, unload)
quick-test model:
    @echo "🧪 Quick test for {{model}}..."
    uv run mlx-server load {{model}}
    uv run mlx-server status
    uv run mlx-server unload {{model}}

# Show current task
current-task:
    @echo "🎯 Current Focus: Task 6 - Security and Input Validation"
    @echo "📝 Next steps:"
    @echo "   1. Create security utilities"
    @echo "   2. Create authentication middleware"
    @echo "   3. Create rate limiting middleware"
    @echo "   4. Create input sanitization utilities"
    @echo "   5. Test security features"
    @echo "   6. Update documentation" 