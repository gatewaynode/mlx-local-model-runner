"""
Unit tests for configuration management utilities.

This module tests configuration loading, validation, and management
functionality.
"""

import os
import tempfile
import pytest
from unittest.mock import patch, mock_open
from pathlib import Path

from mlx_openai_server.utils.config import (
    ConfigManager, ServerConfig, SecurityConfig, LoggingConfig
)
from mlx_openai_server.models.internal_models import ModelConfig


class TestConfigManager:
    """Test cases for ConfigManager class."""
    
    @pytest.fixture
    def config_manager(self):
        """Create a ConfigManager instance for testing."""
        return ConfigManager()
    
    @pytest.fixture
    def temp_config_dir(self):
        """Create a temporary directory for config files."""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        import shutil
        shutil.rmtree(temp_dir)
    
    def test_default_config(self, config_manager):
        """Test default configuration values."""
        config = config_manager.load_config()
        
        # Check server defaults (accounting for environment variable override)
        assert config["server"]["host"] == "0.0.0.0"
        assert config["server"]["port"] == 8000
        assert config["server"]["workers"] == 1
        # Environment variable MLX_LOG_LEVEL=DEBUG is set by test fixture
        assert config["server"]["log_level"] == "DEBUG"
        assert config["server"]["enable_cors"] is True
        
        # Check model defaults (accounting for environment variable override)
        assert config["model"]["models_directory"] == "~/models"
        assert config["model"]["max_models_in_memory"] == 3
        # Environment variable MLX_DEVICE=cpu is set by test fixture
        assert config["model"]["mlx_device"] == "cpu"
        assert config["model"]["mlx_dtype"] == "float16"
        
        # Check security defaults
        assert config["security"]["enable_api_key_auth"] is False
        assert config["security"]["rate_limit_requests_per_minute"] == 60
        
        # Check logging defaults
        assert config["logging"]["log_format"] == "json"
        assert config["logging"]["enable_request_logging"] is True
    
    def test_load_from_environment(self, config_manager):
        """Test loading configuration from environment variables."""
        with patch.dict(os.environ, {
            "MLX_SERVER_PORT": "9000",
            "MLX_SERVER_HOST": "127.0.0.1",
            "MLX_MODELS_DIRECTORY": "/custom/models",
            "MLX_MAX_MODELS_IN_MEMORY": "5",
            "MLX_DEVICE": "gpu",
            "MLX_ENABLE_API_KEY_AUTH": "true",
            "MLX_RATE_LIMIT_REQUESTS_PER_MINUTE": "120",
            "MLX_LOG_FILE": "/var/log/mlx.log",
            "MLX_LOG_FORMAT": "text"
        }):
            config = config_manager.load_config()
            
            # Check that environment variables override defaults
            assert config["server"]["port"] == 9000
            assert config["server"]["host"] == "127.0.0.1"
            assert config["model"]["models_directory"] == "/custom/models"
            assert config["model"]["max_models_in_memory"] == 5
            assert config["model"]["mlx_device"] == "gpu"
            assert config["security"]["enable_api_key_auth"] is True
            assert config["security"]["rate_limit_requests_per_minute"] == 120
            assert config["logging"]["log_file"] == "/var/log/mlx.log"
            assert config["logging"]["log_format"] == "text"
    
    def test_load_yaml_config_file(self, config_manager, temp_config_dir):
        """Test loading configuration from YAML file."""
        yaml_config = """
server:
  host: "localhost"
  port: 8080
  workers: 4
model:
  models_directory: "/opt/models"
  max_models_in_memory: 10
security:
  enable_api_key_auth: true
logging:
  log_file: "/var/log/mlx.yaml"
"""
        
        config_file = os.path.join(temp_config_dir, "config.yaml")
        with open(config_file, "w") as f:
            f.write(yaml_config)
        
        config_manager.config_file = config_file
        config = config_manager.load_config()
        
        assert config["server"]["host"] == "localhost"
        # Environment variable MLX_SERVER_PORT=8000 overrides config file value
        assert config["server"]["port"] == 8000
        assert config["server"]["workers"] == 4
        assert config["model"]["models_directory"] == "/opt/models"
        assert config["model"]["max_models_in_memory"] == 10
        assert config["security"]["enable_api_key_auth"] is True
        assert config["logging"]["log_file"] == "/var/log/mlx.yaml"
    
    def test_load_toml_config_file(self, config_manager, temp_config_dir):
        """Test loading configuration from TOML file."""
        toml_config = """
[server]
host = "localhost"
port = 8080
workers = 4

[model]
models_directory = "/opt/models"
max_models_in_memory = 10

[security]
enable_api_key_auth = true

[logging]
log_file = "/var/log/mlx.toml"
"""
        
        config_file = os.path.join(temp_config_dir, "config.toml")
        with open(config_file, "w") as f:
            f.write(toml_config)
        
        config_manager.config_file = config_file
        config = config_manager.load_config()
        
        assert config["server"]["host"] == "localhost"
        # Environment variable MLX_SERVER_PORT=8000 overrides config file value
        assert config["server"]["port"] == 8000
        assert config["server"]["workers"] == 4
        assert config["model"]["models_directory"] == "/opt/models"
        assert config["model"]["max_models_in_memory"] == 10
        assert config["security"]["enable_api_key_auth"] is True
        assert config["logging"]["log_file"] == "/var/log/mlx.toml"
    
    def test_load_json_config_file(self, config_manager, temp_config_dir):
        """Test loading configuration from JSON file."""
        json_config = """
{
  "server": {
    "host": "localhost",
    "port": 8080,
    "workers": 4
  },
  "model": {
    "models_directory": "/opt/models",
    "max_models_in_memory": 10
  },
  "security": {
    "enable_api_key_auth": true
  },
  "logging": {
    "log_file": "/var/log/mlx.json"
  }
}
"""
        
        config_file = os.path.join(temp_config_dir, "config.json")
        with open(config_file, "w") as f:
            f.write(json_config)
        
        config_manager.config_file = config_file
        config = config_manager.load_config()
        
        assert config["server"]["host"] == "localhost"
        # Environment variable MLX_SERVER_PORT=8000 overrides config file value
        assert config["server"]["port"] == 8000
        assert config["server"]["workers"] == 4
        assert config["model"]["models_directory"] == "/opt/models"
        assert config["model"]["max_models_in_memory"] == 10
        assert config["security"]["enable_api_key_auth"] is True
        assert config["logging"]["log_file"] == "/var/log/mlx.json"
    
    def test_config_file_not_found(self, config_manager):
        """Test handling of non-existent config file."""
        config_manager.config_file = "/nonexistent/config.yaml"
        
        # Should not raise an exception, should use defaults
        config = config_manager.load_config()
        assert config["server"]["port"] == 8000  # Default value
    
    def test_invalid_config_file_format(self, config_manager, temp_config_dir):
        """Test handling of invalid config file format."""
        config_file = os.path.join(temp_config_dir, "config.invalid")
        with open(config_file, "w") as f:
            f.write("invalid format")
        
        config_manager.config_file = config_file
        
        with pytest.raises(ValueError, match="Unsupported configuration file format"):
            config_manager.load_config()
    
    def test_get_model_config(self, config_manager):
        """Test getting ModelConfig object."""
        model_config = config_manager.get_model_config()
        
        assert isinstance(model_config, ModelConfig)
        assert model_config.models_directory == "~/models"
        assert model_config.max_models_in_memory == 3
        # Environment variable MLX_DEVICE=cpu is set by test fixture
        assert model_config.mlx_device == "cpu"
        assert model_config.mlx_dtype == "float16"
    
    def test_get_server_config(self, config_manager):
        """Test getting ServerConfig object."""
        server_config = config_manager.get_server_config()
        
        assert isinstance(server_config, ServerConfig)
        assert server_config.host == "0.0.0.0"
        assert server_config.port == 8000
        assert server_config.workers == 1
        # Environment variable MLX_LOG_LEVEL=DEBUG is set by test fixture
        assert server_config.log_level == "DEBUG"
        assert server_config.enable_cors is True
        assert server_config.cors_origins == ["*"]
    
    def test_get_security_config(self, config_manager):
        """Test getting SecurityConfig object."""
        security_config = config_manager.get_security_config()
        
        assert isinstance(security_config, SecurityConfig)
        assert security_config.enable_api_key_auth is False
        assert security_config.api_key_header == "Authorization"
        assert security_config.rate_limit_requests_per_minute == 60
        assert security_config.rate_limit_burst_size == 100
        assert security_config.max_request_size_mb == 10
        assert security_config.enable_request_logging is True
        assert security_config.mask_sensitive_data is True
    
    def test_get_logging_config(self, config_manager):
        """Test getting LoggingConfig object."""
        logging_config = config_manager.get_logging_config()
        
        assert isinstance(logging_config, LoggingConfig)
        assert logging_config.log_format == "json"
        assert logging_config.log_file is None
        assert logging_config.log_rotation == "daily"
        assert logging_config.log_retention_days == 30
        assert logging_config.enable_request_logging is True
        assert logging_config.enable_performance_logging is True
        assert logging_config.enable_error_logging is True
    
    def test_validate_config_valid(self, config_manager):
        """Test configuration validation with valid config."""
        errors = config_manager.validate_config()
        assert len(errors) == 0
    
    def test_validate_config_invalid_port(self, config_manager):
        """Test configuration validation with invalid port."""
        with patch.dict(os.environ, {"MLX_SERVER_PORT": "99999"}):
            errors = config_manager.validate_config()
            assert len(errors) > 0
            assert any("port must be between 1 and 65535" in error for error in errors)
    
    def test_validate_config_invalid_models_directory(self, config_manager):
        """Test configuration validation with invalid models directory."""
        with patch.dict(os.environ, {"MLX_MODELS_DIRECTORY": "/nonexistent/directory"}):
            with patch('os.path.exists', return_value=False):
                errors = config_manager.validate_config()
                assert len(errors) > 0
                assert any("does not exist" in error for error in errors)
    
    def test_validate_config_invalid_max_models(self, config_manager):
        """Test configuration validation with invalid max models."""
        with patch.dict(os.environ, {"MLX_MAX_MODELS_IN_MEMORY": "0"}):
            errors = config_manager.validate_config()
            assert len(errors) > 0
            assert any("must be at least 1" in error for error in errors)
    
    def test_validate_config_invalid_device(self, config_manager):
        """Test configuration validation with invalid MLX device."""
        with patch.dict(os.environ, {"MLX_DEVICE": "invalid_device"}):
            errors = config_manager.validate_config()
            assert len(errors) > 0
            assert any("MLX device must be one of" in error for error in errors)
    
    def test_validate_config_invalid_dtype(self, config_manager):
        """Test configuration validation with invalid MLX dtype."""
        with patch.dict(os.environ, {"MLX_DTYPE": "invalid_dtype"}):
            errors = config_manager.validate_config()
            assert len(errors) > 0
            assert any("MLX dtype must be one of" in error for error in errors)
    
    def test_create_default_config_file_yaml(self, config_manager, temp_config_dir):
        """Test creating default YAML configuration file."""
        config_file = os.path.join(temp_config_dir, "default.yaml")
        config_manager.create_default_config_file(config_file)
        
        assert os.path.exists(config_file)
        
        # Load the created file and verify it has default values
        config_manager.config_file = config_file
        config = config_manager.load_config()
        
        assert config["server"]["port"] == 8000
        assert config["model"]["models_directory"] == "~/models"
        assert config["security"]["enable_api_key_auth"] is False
    
    def test_create_default_config_file_toml(self, config_manager, temp_config_dir):
        """Test creating default TOML configuration file."""
        config_file = os.path.join(temp_config_dir, "default.toml")
        config_manager.create_default_config_file(config_file)
        
        assert os.path.exists(config_file)
        
        # Load the created file and verify it has default values
        config_manager.config_file = config_file
        config = config_manager.load_config()
        
        assert config["server"]["port"] == 8000
        assert config["model"]["models_directory"] == "~/models"
        assert config["security"]["enable_api_key_auth"] is False
    
    def test_create_default_config_file_json(self, config_manager, temp_config_dir):
        """Test creating default JSON configuration file."""
        config_file = os.path.join(temp_config_dir, "default.json")
        config_manager.create_default_config_file(config_file)
        
        assert os.path.exists(config_file)
        
        # Load the created file and verify it has default values
        config_manager.config_file = config_file
        config = config_manager.load_config()
        
        assert config["server"]["port"] == 8000
        assert config["model"]["models_directory"] == "~/models"
        assert config["security"]["enable_api_key_auth"] is False
    
    def test_create_default_config_file_invalid_format(self, config_manager, temp_config_dir):
        """Test creating default config file with invalid format."""
        config_file = os.path.join(temp_config_dir, "default.invalid")
        
        with pytest.raises(ValueError, match="Unsupported configuration file format"):
            config_manager.create_default_config_file(config_file)
    
    def test_environment_variable_precedence(self, config_manager, temp_config_dir):
        """Test that environment variables take precedence over config files."""
        # Create config file with some values
        yaml_config = """
server:
  port: 8080
model:
  models_directory: "/config/models"
"""
        config_file = os.path.join(temp_config_dir, "config.yaml")
        with open(config_file, "w") as f:
            f.write(yaml_config)
        
        config_manager.config_file = config_file
        
        # Set environment variables that should override config file
        with patch.dict(os.environ, {
            "MLX_SERVER_PORT": "9000",
            "MLX_MODELS_DIRECTORY": "/env/models"
        }):
            config = config_manager.load_config()
            
            # Environment variables should take precedence
            assert config["server"]["port"] == 9000
            assert config["model"]["models_directory"] == "/env/models"
    
    def test_boolean_environment_variables(self, config_manager):
        """Test parsing of boolean environment variables."""
        with patch.dict(os.environ, {
            "MLX_ENABLE_API_KEY_AUTH": "true",
            "MLX_MASK_SENSITIVE_DATA": "false"
        }):
            config = config_manager.load_config()
            
            assert config["security"]["enable_api_key_auth"] is True
            # Environment variable MLX_MASK_SENSITIVE_DATA=false overrides default
            assert config["security"]["mask_sensitive_data"] is False


class TestConfigDataclasses:
    """Test cases for configuration dataclasses."""
    
    def test_server_config_defaults(self):
        """Test ServerConfig default values."""
        config = ServerConfig()
        
        assert config.host == "0.0.0.0"
        assert config.port == 8000
        assert config.workers == 1
        assert config.log_level == "INFO"
        assert config.enable_cors is True
        assert config.cors_origins == ["*"]
    
    def test_server_config_custom_values(self):
        """Test ServerConfig with custom values."""
        config = ServerConfig(
            host="localhost",
            port=9000,
            workers=4,
            log_level="DEBUG",
            enable_cors=False,
            cors_origins=["http://localhost:3000"]
        )
        
        assert config.host == "localhost"
        assert config.port == 9000
        assert config.workers == 4
        assert config.log_level == "DEBUG"
        assert config.enable_cors is False
        assert config.cors_origins == ["http://localhost:3000"]
    
    def test_security_config_defaults(self):
        """Test SecurityConfig default values."""
        config = SecurityConfig()
        
        assert config.enable_api_key_auth is False
        assert config.api_key_header == "Authorization"
        assert config.rate_limit_requests_per_minute == 60
        assert config.rate_limit_burst_size == 100
        assert config.max_request_size_mb == 10
        assert config.enable_request_logging is True
        assert config.mask_sensitive_data is True
    
    def test_logging_config_defaults(self):
        """Test LoggingConfig default values."""
        config = LoggingConfig()
        
        assert config.log_format == "json"
        assert config.log_file is None
        assert config.log_rotation == "daily"
        assert config.log_retention_days == 30
        assert config.enable_request_logging is True
        assert config.enable_performance_logging is True
        assert config.enable_error_logging is True 