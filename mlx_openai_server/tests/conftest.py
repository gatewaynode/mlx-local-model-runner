"""
Pytest configuration and shared fixtures for MLX OpenAI API server tests.

This module provides common fixtures and configuration for all test modules.
"""

import os
import tempfile
import shutil
import pytest
from unittest.mock import Mock, patch
from pathlib import Path

from mlx_openai_server.models.internal_models import ModelConfig
from mlx_openai_server.utils.config import ConfigManager


@pytest.fixture(scope="session")
def temp_test_dir():
    """Create a temporary directory for the entire test session."""
    temp_dir = tempfile.mkdtemp(prefix="mlx_test_")
    yield temp_dir
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture
def temp_models_dir(temp_test_dir):
    """Create a temporary models directory for testing."""
    models_dir = os.path.join(temp_test_dir, "models")
    os.makedirs(models_dir, exist_ok=True)
    yield models_dir


@pytest.fixture
def mock_model_config(temp_models_dir):
    """Create a mock model configuration for testing."""
    return ModelConfig(
        models_directory=temp_models_dir,
        max_models_in_memory=2,
        model_cache_timeout_minutes=30,
        enable_memory_monitoring=True,
        enable_token_tracking=True,
        mlx_device="cpu",
        mlx_dtype="float16"
    )


@pytest.fixture
def mock_config_manager():
    """Create a mock configuration manager for testing."""
    return ConfigManager()


@pytest.fixture
def sample_model_directory(temp_models_dir):
    """Create a sample model directory with required files."""
    model_dir = os.path.join(temp_models_dir, "sample-model")
    os.makedirs(model_dir, exist_ok=True)
    
    # Create tokenizer files
    tokenizer_config = {
        "model_type": "llama",
        "vocab_size": 32000,
        "pad_token": "<pad>",
        "unk_token": "<unk>",
        "bos_token": "<s>",
        "eos_token": "</s>"
    }
    
    import json
    with open(os.path.join(model_dir, "tokenizer.json"), "w") as f:
        f.write('{"test": "tokenizer"}')
    
    with open(os.path.join(model_dir, "tokenizer_config.json"), "w") as f:
        json.dump(tokenizer_config, f)
    
    # Create model config
    model_config = {
        "model_type": "llama",
        "num_parameters": 7000000000,
        "max_position_embeddings": 4096,
        "hidden_size": 4096,
        "num_attention_heads": 32,
        "num_hidden_layers": 32
    }
    
    with open(os.path.join(model_dir, "config.json"), "w") as f:
        json.dump(model_config, f)
    
    # Create dummy model file
    with open(os.path.join(model_dir, "model.safetensors"), "w") as f:
        f.write("dummy model data")
    
    return model_dir


@pytest.fixture
def mock_mlx_model():
    """Create a mock MLX model for testing."""
    model = Mock()
    model.parameters = Mock(return_value={})
    return model


@pytest.fixture
def mock_tokenizer():
    """Create a mock tokenizer for testing."""
    tokenizer = Mock()
    tokenizer.chat_template = None
    tokenizer.encode = Mock(return_value=[1, 2, 3, 4])
    tokenizer.decode = Mock(return_value="test response")
    tokenizer.apply_chat_template = Mock(return_value="formatted prompt")
    return tokenizer


@pytest.fixture
def mock_model_instance(mock_mlx_model, mock_tokenizer, sample_model_directory):
    """Create a mock model instance for testing."""
    from mlx_openai_server.models.internal_models import ModelInstance, ModelMetadata
    
    metadata = ModelMetadata(
        name="sample-model",
        path=sample_model_directory,
        model_type="llama",
        parameters=7000000000,
        context_length=4096
    )
    
    return ModelInstance(
        name="sample-model",
        model=mock_mlx_model,
        tokenizer=mock_tokenizer,
        metadata=metadata,
        memory_usage_mb=100.0
    )


@pytest.fixture(autouse=True)
def setup_logging():
    """Setup logging for tests."""
    import logging
    logging.basicConfig(
        level=logging.DEBUG,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )


@pytest.fixture(autouse=True)
def mock_mlx_imports():
    """Mock MLX imports to avoid actual MLX operations in tests."""
    with patch('mlx_openai_server.core.model_manager.mx') as mock_mx:
        with patch('mlx_openai_server.core.model_manager.load') as mock_load:
            with patch('mlx_openai_server.core.model_manager.generate') as mock_generate:
                # Setup mock MLX
                mock_mx.gpu = "gpu"
                mock_mx.cpu = "cpu"
                mock_mx.set_default_device = Mock()
                
                # Setup mock load function
                mock_load.return_value = (Mock(), Mock())
                
                # Setup mock generate function
                mock_generate.return_value = "Generated response"
                
                yield {
                    'mx': mock_mx,
                    'load': mock_load,
                    'generate': mock_generate
                }


@pytest.fixture
def mock_psutil():
    """Mock psutil for memory measurement tests."""
    with patch('mlx_openai_server.core.model_manager.psutil') as mock_psutil:
        mock_process = Mock()
        mock_process.memory_info.return_value = Mock(rss=100 * 1024 * 1024)  # 100MB
        mock_psutil.Process.return_value = mock_process
        yield mock_psutil


# Test markers
def pytest_configure(config):
    """Configure pytest with custom markers."""
    config.addinivalue_line(
        "markers", "unit: mark test as a unit test"
    )
    config.addinivalue_line(
        "markers", "integration: mark test as an integration test"
    )
    config.addinivalue_line(
        "markers", "slow: mark test as slow running"
    )
    config.addinivalue_line(
        "markers", "security: mark test as a security test"
    )


# Test collection customization
def pytest_collection_modifyitems(config, items):
    """Modify test collection to add markers based on test names."""
    for item in items:
        # Add unit marker to test files in test_utils and test_core
        if "test_utils" in str(item.fspath) or "test_core" in str(item.fspath):
            item.add_marker(pytest.mark.unit)
        
        # Add integration marker to test files in test_api
        if "test_api" in str(item.fspath):
            item.add_marker(pytest.mark.integration)
        
        # Add slow marker to tests that might be slow
        if any(keyword in item.name for keyword in ["load", "memory", "performance"]):
            item.add_marker(pytest.mark.slow)
        
        # Add security marker to security-related tests
        if any(keyword in item.name for keyword in ["security", "auth", "validation"]):
            item.add_marker(pytest.mark.security)


# Test reporting
def pytest_terminal_summary(terminalreporter, exitstatus, config):
    """Add custom summary information to test output."""
    if exitstatus == 0:
        terminalreporter.write_sep("=", "MLX OpenAI API Server Tests Completed Successfully")
    else:
        terminalreporter.write_sep("=", "MLX OpenAI API Server Tests Failed")


# Environment setup for tests
@pytest.fixture(autouse=True)
def setup_test_environment():
    """Setup test environment variables."""
    test_env = {
        "MLX_SERVER_PORT": "8000",
        "MLX_LOG_LEVEL": "DEBUG",
        "MLX_DEVICE": "cpu",
        "MLX_DTYPE": "float16"
    }
    
    with patch.dict(os.environ, test_env, clear=False):
        yield


# Performance testing utilities
@pytest.fixture
def performance_timer():
    """Fixture for measuring test performance."""
    import time
    
    class Timer:
        def __init__(self):
            self.start_time = None
            self.end_time = None
        
        def start(self):
            self.start_time = time.time()
        
        def stop(self):
            self.end_time = time.time()
        
        @property
        def elapsed(self):
            if self.start_time and self.end_time:
                return self.end_time - self.start_time
            return None
    
    return Timer()


# Memory testing utilities
@pytest.fixture
def memory_monitor():
    """Fixture for monitoring memory usage during tests."""
    import psutil
    import os
    
    class MemoryMonitor:
        def __init__(self):
            self.process = psutil.Process(os.getpid())
            self.initial_memory = None
        
        def start(self):
            self.initial_memory = self.process.memory_info().rss
        
        def get_usage(self):
            current_memory = self.process.memory_info().rss
            if self.initial_memory:
                return current_memory - self.initial_memory
            return current_memory
        
        def get_usage_mb(self):
            return self.get_usage() / (1024 * 1024)
    
    return MemoryMonitor() 