# Justfile - Essential Commands

A simple [Just](https://github.com/casey/just) command runner for the MLX OpenAI API Server.

## 🚀 Quick Start

```bash
# Show all available commands
just

# Setup development environment
just setup

# Start interactive REPL
just repl
```

## 📋 Essential Commands

### Model Management
```bash
# Show server status
just status

# List all models
just list

# Validate a model
just validate <model_name>

# Load a model
just load <model_name>

# Unload a model
just unload <model_name>

# Quick test (load, status, unload)
just quick-test <model_name>
```

### Development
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

### CLI Access
```bash
# Run CLI directly
just cli

# Show configuration
just config

# Show statistics
just stats
```

## 🎯 Examples

```bash
# Quick model test
just quick-test WhiteRabbitNeo-V3-7B

# Start REPL for development
just repl

# Check current task
just current-task

# Run all tests
just test
```

## 🎨 Features

- **Simple**: Only essential commands for development
- **Fast**: Direct access to common tasks
- **Clear**: Self-documenting command names
- **Integrated**: Works seamlessly with `uv` and our CLI

The justfile provides quick shortcuts for the most common development tasks without overwhelming complexity. 