"""
Unit tests for the ModelManager class.

This module tests all aspects of model loading, unloading, caching,
and memory management functionality.
"""

import os
import tempfile
import shutil
import pytest
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime

from mlx_openai_server.core.model_manager import (
    ModelManager, ModelManagerError, ModelNotFoundError, ModelLoadError
)
from mlx_openai_server.models.internal_models import (
    ModelConfig, ModelInstance, ModelMetadata, ModelStatus,
    ModelLoadResult, ModelUnloadResult, ModelValidationResult
)


class TestModelManager:
    """Test cases for ModelManager class."""
    
    @pytest.fixture
    def temp_models_dir(self):
        """Create a temporary models directory for testing."""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        shutil.rmtree(temp_dir)
    
    @pytest.fixture
    def mock_model_config(self):
        """Create a mock model configuration."""
        return ModelConfig(
            models_directory="~/test_models",
            max_models_in_memory=2,
            model_cache_timeout_minutes=30,
            enable_memory_monitoring=True,
            enable_token_tracking=True,
            mlx_device="cpu",
            mlx_dtype="float16"
        )
    
    @pytest.fixture
    def model_manager(self, temp_models_dir, mock_model_config):
        """Create a ModelManager instance for testing."""
        with patch('mlx_openai_server.core.model_manager.config_manager.get_model_config', return_value=mock_model_config):
            with patch('os.path.expanduser', return_value=temp_models_dir):
                manager = ModelManager(mock_model_config)
                yield manager
                manager.cleanup()
    
    def test_initialization(self, model_manager, temp_models_dir):
        """Test ModelManager initialization."""
        assert model_manager.models_directory == temp_models_dir
        assert model_manager.max_models_in_memory == 2
        assert len(model_manager._loaded_models) == 0
        assert len(model_manager._model_metadata) == 0
    
    def test_list_available_models_empty_directory(self, model_manager):
        """Test listing models when directory is empty."""
        models = model_manager.list_available_models()
        assert models == []
    
    def test_list_available_models_with_models(self, model_manager, temp_models_dir):
        """Test listing models when models exist."""
        # Create mock model directories
        model1_dir = os.path.join(temp_models_dir, "test-model-1")
        model2_dir = os.path.join(temp_models_dir, "test-model-2")
        os.makedirs(model1_dir)
        os.makedirs(model2_dir)
        
        # Add required files to make them valid model directories
        with open(os.path.join(model1_dir, "tokenizer.json"), "w") as f:
            f.write('{"test": "data"}')
        with open(os.path.join(model2_dir, "model.safetensors"), "w") as f:
            f.write("dummy data")
        
        models = model_manager.list_available_models()
        assert len(models) == 2
        assert "test-model-1" in models
        assert "test-model-2" in models
    
    def test_validate_model_not_found(self, model_manager):
        """Test model validation when model doesn't exist."""
        result = model_manager.validate_model("nonexistent-model")
        assert not result.is_valid
        assert len(result.validation_errors) > 0
        assert "not found" in result.validation_errors[0]
    
    def test_validate_model_valid(self, model_manager, temp_models_dir):
        """Test model validation for a valid model."""
        # Create a valid model directory
        model_dir = os.path.join(temp_models_dir, "valid-model")
        os.makedirs(model_dir)
        
        # Add required files
        with open(os.path.join(model_dir, "tokenizer.json"), "w") as f:
            f.write('{"test": "data"}')
        with open(os.path.join(model_dir, "model.safetensors"), "w") as f:
            f.write("dummy data")
        
        result = model_manager.validate_model("valid-model")
        assert result.is_valid
        assert len(result.validation_errors) == 0
    
    def test_validate_model_missing_files(self, model_manager, temp_models_dir):
        """Test model validation when required files are missing."""
        # Create model directory without required files
        model_dir = os.path.join(temp_models_dir, "incomplete-model")
        os.makedirs(model_dir)
        
        result = model_manager.validate_model("incomplete-model")
        assert not result.is_valid
        assert len(result.validation_errors) > 0
        assert "No model weights file found" in result.validation_errors
    
    @patch('mlx_openai_server.core.model_manager.load')
    def test_load_model_success(self, mock_load, model_manager, temp_models_dir):
        """Test successful model loading."""
        # Create model directory
        model_dir = os.path.join(temp_models_dir, "test-model")
        os.makedirs(model_dir)
        with open(os.path.join(model_dir, "tokenizer.json"), "w") as f:
            f.write('{"test": "data"}')
        
        # Mock MLX-LM load function
        mock_model = Mock()
        mock_tokenizer = Mock()
        mock_tokenizer.chat_template = None
        mock_load.return_value = (mock_model, mock_tokenizer)
        
        # Mock memory measurement
        with patch.object(model_manager, '_measure_memory_usage', return_value=100.0):
            result = model_manager.load_model("test-model")
        
        assert result.success
        assert result.model_name == "test-model"
        assert result.model_instance is not None
        assert result.model_instance.name == "test-model"
        assert result.model_instance.model == mock_model
        assert result.model_instance.tokenizer == mock_tokenizer
        assert result.memory_usage_mb == 100.0
        assert result.load_time_seconds > 0
    
    def test_load_model_not_found(self, model_manager):
        """Test model loading when model doesn't exist."""
        result = model_manager.load_model("nonexistent-model")
        assert not result.success
        assert "not found" in result.error_message
    
    @patch('mlx_openai_server.core.model_manager.load')
    def test_load_model_already_loaded(self, mock_load, model_manager, temp_models_dir):
        """Test loading a model that's already loaded."""
        # Create model directory
        model_dir = os.path.join(temp_models_dir, "test-model")
        os.makedirs(model_dir)
        with open(os.path.join(model_dir, "tokenizer.json"), "w") as f:
            f.write('{"test": "data"}')
        
        # Mock MLX-LM load function
        mock_model = Mock()
        mock_tokenizer = Mock()
        mock_load.return_value = (mock_model, mock_tokenizer)
        
        # Load model first time
        with patch.object(model_manager, '_measure_memory_usage', return_value=100.0):
            result1 = model_manager.load_model("test-model")
        
        # Load model second time (should return cached instance)
        result2 = model_manager.load_model("test-model")
        
        assert result1.success
        assert result2.success
        assert result2.load_time_seconds == 0.0  # Cached, no load time
        assert result2.model_instance == result1.model_instance
    
    @patch('mlx_openai_server.core.model_manager.load')
    def test_load_model_memory_pressure(self, mock_load, model_manager, temp_models_dir):
        """Test model loading with memory pressure (LRU eviction)."""
        # Create three model directories
        for i in range(3):
            model_dir = os.path.join(temp_models_dir, f"test-model-{i}")
            os.makedirs(model_dir)
            with open(os.path.join(model_dir, "tokenizer.json"), "w") as f:
                f.write('{"test": "data"}')
        
        # Mock MLX-LM load function
        mock_model = Mock()
        mock_tokenizer = Mock()
        mock_load.return_value = (mock_model, mock_tokenizer)
        
        # Load first two models (fills cache)
        with patch.object(model_manager, '_measure_memory_usage', return_value=100.0):
            result1 = model_manager.load_model("test-model-0")
            result2 = model_manager.load_model("test-model-1")
        
        assert result1.success
        assert result2.success
        assert len(model_manager._loaded_models) == 2
        
        # Load third model (should evict least recently used)
        result3 = model_manager.load_model("test-model-2")
        assert result3.success
        assert len(model_manager._loaded_models) == 2  # Still max 2
        assert "test-model-2" in model_manager._loaded_models
    
    def test_unload_model_success(self, model_manager):
        """Test successful model unloading."""
        # First load a model
        with patch.object(model_manager, '_model_exists', return_value=True):
            with patch.object(model_manager, '_load_model_from_disk') as mock_load:
                mock_model = Mock()
                mock_tokenizer = Mock()
                mock_load.return_value = (mock_model, mock_tokenizer)
                
                with patch.object(model_manager, '_measure_memory_usage', return_value=100.0):
                    load_result = model_manager.load_model("test-model")
        
        # Then unload it
        unload_result = model_manager.unload_model("test-model")
        
        assert unload_result.success
        assert unload_result.model_name == "test-model"
        assert unload_result.memory_freed_mb == 100.0
        assert unload_result.unload_time_seconds >= 0
        assert len(model_manager._loaded_models) == 0
    
    def test_unload_model_not_loaded(self, model_manager):
        """Test unloading a model that's not loaded."""
        result = model_manager.unload_model("nonexistent-model")
        assert not result.success
        assert "not loaded" in result.error_message
    
    def test_get_model(self, model_manager):
        """Test getting a loaded model instance."""
        # Load a model first
        with patch.object(model_manager, '_model_exists', return_value=True):
            with patch.object(model_manager, '_load_model_from_disk') as mock_load:
                mock_model = Mock()
                mock_tokenizer = Mock()
                mock_load.return_value = (mock_model, mock_tokenizer)
                
                with patch.object(model_manager, '_measure_memory_usage', return_value=100.0):
                    model_manager.load_model("test-model")
        
        # Get the model
        model_instance = model_manager.get_model("test-model")
        assert model_instance is not None
        assert model_instance.name == "test-model"
        assert model_instance.model == mock_model
        assert model_instance.tokenizer == mock_tokenizer
    
    def test_get_model_not_loaded(self, model_manager):
        """Test getting a model that's not loaded."""
        model_instance = model_manager.get_model("nonexistent-model")
        assert model_instance is None
    
    def test_is_model_loaded(self, model_manager):
        """Test checking if a model is loaded."""
        assert not model_manager.is_model_loaded("test-model")
        
        # Load a model
        with patch.object(model_manager, '_model_exists', return_value=True):
            with patch.object(model_manager, '_load_model_from_disk') as mock_load:
                mock_model = Mock()
                mock_tokenizer = Mock()
                mock_load.return_value = (mock_model, mock_tokenizer)
                
                with patch.object(model_manager, '_measure_memory_usage', return_value=100.0):
                    model_manager.load_model("test-model")
        
        assert model_manager.is_model_loaded("test-model")
    
    def test_get_loaded_models(self, model_manager):
        """Test getting list of loaded models."""
        assert model_manager.get_loaded_models() == []
        
        # Load a model
        with patch.object(model_manager, '_model_exists', return_value=True):
            with patch.object(model_manager, '_load_model_from_disk') as mock_load:
                mock_model = Mock()
                mock_tokenizer = Mock()
                mock_load.return_value = (mock_model, mock_tokenizer)
                
                with patch.object(model_manager, '_measure_memory_usage', return_value=100.0):
                    model_manager.load_model("test-model")
        
        loaded_models = model_manager.get_loaded_models()
        assert len(loaded_models) == 1
        assert "test-model" in loaded_models
    
    def test_get_memory_usage(self, model_manager):
        """Test getting memory usage information."""
        memory_usage = model_manager.get_memory_usage()
        assert isinstance(memory_usage, dict)
        assert len(memory_usage) == 0
        
        # Load a model and check memory usage
        with patch.object(model_manager, '_model_exists', return_value=True):
            with patch.object(model_manager, '_load_model_from_disk') as mock_load:
                mock_model = Mock()
                mock_tokenizer = Mock()
                mock_load.return_value = (mock_model, mock_tokenizer)
                
                with patch.object(model_manager, '_measure_memory_usage', return_value=150.0):
                    model_manager.load_model("test-model")
        
        memory_usage = model_manager.get_memory_usage()
        assert len(memory_usage) == 1
        assert memory_usage["test-model"] == 150.0
    
    def test_get_total_memory_usage(self, model_manager):
        """Test getting total memory usage."""
        assert model_manager.get_total_memory_usage() == 0.0
        
        # Load a model and check total memory
        with patch.object(model_manager, '_model_exists', return_value=True):
            with patch.object(model_manager, '_load_model_from_disk') as mock_load:
                mock_model = Mock()
                mock_tokenizer = Mock()
                mock_load.return_value = (mock_model, mock_tokenizer)
                
                with patch.object(model_manager, '_measure_memory_usage', return_value=200.0):
                    model_manager.load_model("test-model")
        
        assert model_manager.get_total_memory_usage() == 200.0
    
    def test_get_statistics(self, model_manager):
        """Test getting model manager statistics."""
        stats = model_manager.get_statistics()
        
        expected_keys = [
            "loaded_models_count", "total_models_available", "total_memory_usage_mb",
            "load_count", "unload_count", "average_load_time", "average_unload_time",
            "max_models_in_memory"
        ]
        
        for key in expected_keys:
            assert key in stats
        
        assert stats["loaded_models_count"] == 0
        assert stats["load_count"] == 0
        assert stats["unload_count"] == 0
        assert stats["max_models_in_memory"] == 2
    
    def test_cleanup(self, model_manager):
        """Test cleanup functionality."""
        # Load a model first
        with patch.object(model_manager, '_model_exists', return_value=True):
            with patch.object(model_manager, '_load_model_from_disk') as mock_load:
                mock_model = Mock()
                mock_tokenizer = Mock()
                mock_load.return_value = (mock_model, mock_tokenizer)
                
                with patch.object(model_manager, '_measure_memory_usage', return_value=100.0):
                    model_manager.load_model("test-model")
        
        assert len(model_manager._loaded_models) == 1
        
        # Cleanup
        model_manager.cleanup()
        
        assert len(model_manager._loaded_models) == 0
    
    def test_extract_model_metadata_with_config(self, model_manager, temp_models_dir):
        """Test extracting model metadata from config file."""
        # Create model directory with config.json
        model_dir = os.path.join(temp_models_dir, "test-model")
        os.makedirs(model_dir)
        
        config_data = {
            "model_type": "llama",
            "num_parameters": 7000000000,
            "max_position_embeddings": 4096
        }
        
        import json
        with open(os.path.join(model_dir, "config.json"), "w") as f:
            json.dump(config_data, f)
        
        metadata = model_manager._extract_model_metadata("test-model", model_dir)
        
        assert metadata is not None
        assert metadata.name == "test-model"
        assert metadata.model_type == "llama"
        assert metadata.parameters == 7000000000
        assert metadata.context_length == 4096
    
    def test_extract_model_metadata_without_config(self, model_manager, temp_models_dir):
        """Test extracting model metadata without config file."""
        # Create model directory without config file
        model_dir = os.path.join(temp_models_dir, "test-model")
        os.makedirs(model_dir)
        
        metadata = model_manager._extract_model_metadata("test-model", model_dir)
        
        assert metadata is not None
        assert metadata.name == "test-model"
        assert metadata.model_type == "unknown"
        assert metadata.parameters == 0
        assert metadata.context_length == 4096
    
    @patch('mlx_openai_server.core.model_manager.mx')
    def test_setup_mlx_device_auto(self, mock_mx, mock_model_config):
        """Test MLX device setup with auto selection."""
        mock_model_config.mlx_device = "auto"
        
        with patch('os.path.expanduser', return_value="/tmp"):
            manager = ModelManager(mock_model_config)
        
        # Should not call set_default_device for auto
        mock_mx.set_default_device.assert_not_called()
    
    @patch('mlx_openai_server.core.model_manager.mx')
    def test_setup_mlx_device_gpu(self, mock_mx, mock_model_config):
        """Test MLX device setup with GPU selection."""
        mock_model_config.mlx_device = "gpu"
        
        with patch('os.path.expanduser', return_value="/tmp"):
            manager = ModelManager(mock_model_config)
        
        mock_mx.set_default_device.assert_called_once_with(mock_mx.gpu)
    
    @patch('mlx_openai_server.core.model_manager.mx')
    def test_setup_mlx_device_cpu(self, mock_mx, mock_model_config):
        """Test MLX device setup with CPU selection."""
        mock_model_config.mlx_device = "cpu"
        
        with patch('os.path.expanduser', return_value="/tmp"):
            manager = ModelManager(mock_model_config)
        
        mock_mx.set_default_device.assert_called_once_with(mock_mx.cpu)


class TestModelManagerErrors:
    """Test error handling in ModelManager."""
    
    @pytest.fixture
    def model_manager(self):
        """Create a ModelManager instance for error testing."""
        config = ModelConfig(models_directory="/tmp/test", max_models_in_memory=1)
        with patch('os.path.expanduser', return_value="/tmp/test"):
            return ModelManager(config)
    
    def test_load_model_from_disk_error(self, model_manager):
        """Test handling of model loading errors."""
        with patch.object(model_manager, '_model_exists', return_value=True):
            with patch('mlx_openai_server.core.model_manager.load') as mock_load:
                mock_load.side_effect = Exception("Model loading failed")
                
                result = model_manager.load_model("test-model")
                
                assert not result.success
                assert "Model loading failed" in result.error_message
    
    def test_memory_measurement_error(self, model_manager):
        """Test handling of memory measurement errors."""
        with patch.object(model_manager, '_model_exists', return_value=True):
            with patch.object(model_manager, '_load_model_from_disk') as mock_load:
                mock_model = Mock()
                mock_tokenizer = Mock()
                mock_load.return_value = (mock_model, mock_tokenizer)
                
                # Mock _measure_memory_usage to return 0.0 (which it does when there's an error)
                with patch.object(model_manager, '_measure_memory_usage', return_value=0.0):
                    result = model_manager.load_model("test-model")
                
                # Should succeed with 0 memory usage
                assert result.success
                assert result.memory_usage_mb == 0.0 