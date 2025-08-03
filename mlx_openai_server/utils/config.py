"""
Configuration management utilities for the MLX OpenAI API server.

This module handles loading configuration from environment variables,
configuration files, and provides validation and defaults.
"""

import os
import yaml
import toml
from pathlib import Path
from typing import Any, Dict, Optional, Union
from dataclasses import asdict, dataclass

from ..models.internal_models import ModelConfig


@dataclass
class ServerConfig:
    """Server configuration settings."""
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 1
    log_level: str = "INFO"
    enable_cors: bool = True
    cors_origins: list = None
    
    def __post_init__(self):
        if self.cors_origins is None:
            self.cors_origins = ["*"]


@dataclass
class SecurityConfig:
    """Security configuration settings."""
    enable_api_key_auth: bool = False
    api_key_header: str = "Authorization"
    rate_limit_requests_per_minute: int = 60
    rate_limit_burst_size: int = 100
    max_request_size_mb: int = 10
    enable_request_logging: bool = True
    mask_sensitive_data: bool = True


@dataclass
class LoggingConfig:
    """Logging configuration settings."""
    log_format: str = "json"
    log_file: Optional[str] = None
    log_rotation: str = "daily"
    log_retention_days: int = 30
    enable_request_logging: bool = True
    enable_performance_logging: bool = True
    enable_error_logging: bool = True


class ConfigManager:
    """Manages configuration loading and validation."""
    
    def __init__(self, config_file: Optional[str] = None):
        self.config_file = config_file
        self._config_cache: Optional[Dict[str, Any]] = None
    
    def load_config(self) -> Dict[str, Any]:
        """Load configuration from multiple sources with precedence order."""
        config = {}
        
        # 1. Load defaults
        config.update(self._get_default_config())
        
        # 2. Load from config file
        if self.config_file and os.path.exists(self.config_file):
            file_config = self._load_config_file(self.config_file)
            # Deep merge config file with defaults
            for section, section_config in file_config.items():
                if section in config:
                    config[section].update(section_config)
                else:
                    config[section] = section_config
        
        # 3. Load from environment variables (highest precedence)
        env_config = self._load_from_environment()
        # Deep merge environment config
        for section, section_config in env_config.items():
            if section in config:
                config[section].update(section_config)
            else:
                config[section] = section_config
        
        return config
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration values."""
        return {
            "server": {
                "host": "0.0.0.0",
                "port": 8000,
                "workers": 1,
                "log_level": "INFO",
                "enable_cors": True,
                "cors_origins": ["*"]
            },
            "security": {
                "enable_api_key_auth": False,
                "api_key_header": "Authorization",
                "rate_limit_requests_per_minute": 60,
                "rate_limit_burst_size": 100,
                "max_request_size_mb": 10,
                "enable_request_logging": True,
                "mask_sensitive_data": True
            },
            "logging": {
                "log_format": "json",
                "log_file": None,
                "log_rotation": "daily",
                "log_retention_days": 30,
                "enable_request_logging": True,
                "enable_performance_logging": True,
                "enable_error_logging": True
            },
            "model": {
                "models_directory": "~/models",
                "max_models_in_memory": 3,
                "model_cache_timeout_minutes": 30,
                "enable_memory_monitoring": True,
                "enable_token_tracking": True,
                "default_model": "Mistral-7B-Instruct-v0.3-4bit",
                "mlx_device": "auto",
                "mlx_dtype": "float16",
                "mlx_quantization": None
            }
        }
    
    def _load_config_file(self, config_file: str) -> Dict[str, Any]:
        """Load configuration from a file."""
        file_path = Path(config_file)
        
        if not file_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_file}")
        
        try:
            if file_path.suffix.lower() in ['.yaml', '.yml']:
                with open(file_path, 'r', encoding='utf-8') as f:
                    return yaml.safe_load(f) or {}
            elif file_path.suffix.lower() == '.toml':
                with open(file_path, 'r', encoding='utf-8') as f:
                    return toml.load(f)
            elif file_path.suffix.lower() == '.json':
                import json
                with open(file_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            else:
                raise ValueError(f"Unsupported configuration file format: {file_path.suffix}")
        except Exception as e:
            raise ValueError(f"Error loading configuration file {config_file}: {e}")
    
    def _load_from_environment(self) -> Dict[str, Any]:
        """Load configuration from environment variables."""
        config = {}
        
        # Server configuration
        if os.getenv("MLX_SERVER_HOST"):
            config.setdefault("server", {})["host"] = os.getenv("MLX_SERVER_HOST")
        if os.getenv("MLX_SERVER_PORT"):
            config.setdefault("server", {})["port"] = int(os.getenv("MLX_SERVER_PORT"))
        if os.getenv("MLX_SERVER_WORKERS"):
            config.setdefault("server", {})["workers"] = int(os.getenv("MLX_SERVER_WORKERS"))
        if os.getenv("MLX_LOG_LEVEL"):
            config.setdefault("server", {})["log_level"] = os.getenv("MLX_LOG_LEVEL")
        
        # Model configuration
        if os.getenv("MLX_MODELS_DIRECTORY"):
            config.setdefault("model", {})["models_directory"] = os.getenv("MLX_MODELS_DIRECTORY")
        if os.getenv("MLX_MAX_MODELS_IN_MEMORY"):
            config.setdefault("model", {})["max_models_in_memory"] = int(os.getenv("MLX_MAX_MODELS_IN_MEMORY"))
        if os.getenv("MLX_DEFAULT_MODEL"):
            config.setdefault("model", {})["default_model"] = os.getenv("MLX_DEFAULT_MODEL")
        if os.getenv("MLX_DEVICE"):
            config.setdefault("model", {})["mlx_device"] = os.getenv("MLX_DEVICE")
        if os.getenv("MLX_DTYPE"):
            config.setdefault("model", {})["mlx_dtype"] = os.getenv("MLX_DTYPE")
        if os.getenv("MLX_QUANTIZATION"):
            config.setdefault("model", {})["mlx_quantization"] = os.getenv("MLX_QUANTIZATION")
        
        # Security configuration
        if os.getenv("MLX_ENABLE_API_KEY_AUTH"):
            config.setdefault("security", {})["enable_api_key_auth"] = os.getenv("MLX_ENABLE_API_KEY_AUTH").lower() == "true"
        if os.getenv("MLX_RATE_LIMIT_REQUESTS_PER_MINUTE"):
            config.setdefault("security", {})["rate_limit_requests_per_minute"] = int(os.getenv("MLX_RATE_LIMIT_REQUESTS_PER_MINUTE"))
        if os.getenv("MLX_MASK_SENSITIVE_DATA"):
            config.setdefault("security", {})["mask_sensitive_data"] = os.getenv("MLX_MASK_SENSITIVE_DATA").lower() == "true"
        
        # Logging configuration
        if os.getenv("MLX_LOG_FILE"):
            config.setdefault("logging", {})["log_file"] = os.getenv("MLX_LOG_FILE")
        if os.getenv("MLX_LOG_FORMAT"):
            config.setdefault("logging", {})["log_format"] = os.getenv("MLX_LOG_FORMAT")
        
        return config
    
    def get_model_config(self) -> ModelConfig:
        """Get model configuration as a ModelConfig object."""
        config = self.load_config()
        model_config = config.get("model", {})
        
        return ModelConfig(
            models_directory=model_config.get("models_directory", "~/models"),
            max_models_in_memory=model_config.get("max_models_in_memory", 3),
            model_cache_timeout_minutes=model_config.get("model_cache_timeout_minutes", 30),
            enable_memory_monitoring=model_config.get("enable_memory_monitoring", True),
            enable_token_tracking=model_config.get("enable_token_tracking", True),
            default_model=model_config.get("default_model"),
            mlx_device=model_config.get("mlx_device", "auto"),
            mlx_dtype=model_config.get("mlx_dtype", "float16"),
            mlx_quantization=model_config.get("mlx_quantization")
        )
    
    def get_server_config(self) -> ServerConfig:
        """Get server configuration as a ServerConfig object."""
        config = self.load_config()
        server_config = config.get("server", {})
        
        return ServerConfig(
            host=server_config.get("host", "0.0.0.0"),
            port=server_config.get("port", 8000),
            workers=server_config.get("workers", 1),
            log_level=server_config.get("log_level", "INFO"),
            enable_cors=server_config.get("enable_cors", True),
            cors_origins=server_config.get("cors_origins", ["*"])
        )
    
    def get_security_config(self) -> SecurityConfig:
        """Get security configuration as a SecurityConfig object."""
        config = self.load_config()
        security_config = config.get("security", {})
        
        return SecurityConfig(
            enable_api_key_auth=security_config.get("enable_api_key_auth", False),
            api_key_header=security_config.get("api_key_header", "Authorization"),
            rate_limit_requests_per_minute=security_config.get("rate_limit_requests_per_minute", 60),
            rate_limit_burst_size=security_config.get("rate_limit_burst_size", 100),
            max_request_size_mb=security_config.get("max_request_size_mb", 10),
            enable_request_logging=security_config.get("enable_request_logging", True),
            mask_sensitive_data=security_config.get("mask_sensitive_data", True)
        )
    
    def get_logging_config(self) -> LoggingConfig:
        """Get logging configuration as a LoggingConfig object."""
        config = self.load_config()
        logging_config = config.get("logging", {})
        
        return LoggingConfig(
            log_format=logging_config.get("log_format", "json"),
            log_file=logging_config.get("log_file"),
            log_rotation=logging_config.get("log_rotation", "daily"),
            log_retention_days=logging_config.get("log_retention_days", 30),
            enable_request_logging=logging_config.get("enable_request_logging", True),
            enable_performance_logging=logging_config.get("enable_performance_logging", True),
            enable_error_logging=logging_config.get("enable_error_logging", True)
        )
    
    def validate_config(self) -> list:
        """Validate configuration and return list of errors."""
        errors = []
        config = self.load_config()
        
        # Validate server configuration
        server_config = config.get("server", {})
        try:
            port = int(server_config.get("port", 8000))
            if port < 1 or port > 65535:
                errors.append("Server port must be between 1 and 65535")
        except ValueError:
            errors.append("Server port must be a valid integer")
        
        # Validate model configuration
        model_config = config.get("model", {})
        models_dir = model_config.get("models_directory", "~/models")
        expanded_dir = os.path.expanduser(models_dir)
        if not os.path.exists(expanded_dir):
            errors.append(f"Models directory does not exist: {expanded_dir}")
        
        max_models = model_config.get("max_models_in_memory", 3)
        if max_models < 1:
            errors.append("max_models_in_memory must be at least 1")
        
        # Validate MLX device
        mlx_device = model_config.get("mlx_device", "auto")
        valid_devices = ["auto", "cpu", "gpu"]
        if mlx_device not in valid_devices:
            errors.append(f"MLX device must be one of: {valid_devices}")
        
        # Validate MLX dtype
        mlx_dtype = model_config.get("mlx_dtype", "float16")
        valid_dtypes = ["float16", "float32"]
        if mlx_dtype not in valid_dtypes:
            errors.append(f"MLX dtype must be one of: {valid_dtypes}")
        
        return errors
    
    def create_default_config_file(self, file_path: str) -> None:
        """Create a default configuration file."""
        default_config = self._get_default_config()
        file_path = Path(file_path)
        
        try:
            if file_path.suffix.lower() in ['.yaml', '.yml']:
                with open(file_path, 'w', encoding='utf-8') as f:
                    yaml.dump(default_config, f, default_flow_style=False, indent=2)
            elif file_path.suffix.lower() == '.toml':
                with open(file_path, 'w', encoding='utf-8') as f:
                    toml.dump(default_config, f)
            elif file_path.suffix.lower() == '.json':
                import json
                with open(file_path, 'w', encoding='utf-8') as f:
                    json.dump(default_config, f, indent=2)
            else:
                raise ValueError(f"Unsupported configuration file format: {file_path.suffix}")
        except Exception as e:
            raise ValueError(f"Error creating configuration file {file_path}: {e}")


# Global configuration manager instance
config_manager = ConfigManager() 