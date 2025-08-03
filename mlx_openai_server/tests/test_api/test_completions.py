"""
Tests for the completions endpoint.
"""

import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock

from mlx_openai_server.server import app


@pytest.fixture
def client():
    """Create a test client."""
    return TestClient(app)


@pytest.fixture
def mock_model_manager():
    """Mock the model manager."""
    with patch('mlx_openai_server.api.completions.model_manager') as mock:
        # Mock available models
        mock.list_available_models.return_value = ["test-model"]
        
        # Mock validation
        mock.validate_model.return_value = MagicMock(
            is_valid=True,
            metadata=MagicMock(
                created_at=MagicMock(timestamp=lambda: 1234567890),
                parameters=1000000,
                context_length=2048
            )
        )
        
        # Mock loading
        mock.load_model.return_value = MagicMock(
            success=True,
            model_instance=MagicMock(
                model=MagicMock(),
                tokenizer=MagicMock()
            )
        )
        
        yield mock


@pytest.fixture
def mock_generate():
    """Mock the generate function."""
    with patch('mlx_openai_server.api.completions.generate') as mock:
        mock.return_value = "This is a test completion."
        yield mock


def test_completions_basic(client, mock_model_manager, mock_generate):
    """Test basic completion."""
    request_data = {
        "model": "test-model",
        "prompt": "Hello, how are you?"
    }
    
    response = client.post("/v1/completions", json=request_data)
    assert response.status_code == 200
    
    data = response.json()
    assert data["object"] == "text_completion"
    assert data["model"] == "test-model"
    assert len(data["choices"]) == 1
    assert data["choices"][0]["text"] == "This is a test completion."


def test_completions_with_parameters(client, mock_model_manager, mock_generate):
    """Test completion with parameters."""
    request_data = {
        "model": "test-model",
        "prompt": "Hello",
        "temperature": 0.7,
        "max_tokens": 100,
        "top_p": 0.9
    }
    
    response = client.post("/v1/completions", json=request_data)
    assert response.status_code == 200
    
    data = response.json()
    assert data["choices"][0]["text"] == "This is a test completion."


def test_completions_with_suffix(client, mock_model_manager, mock_generate):
    """Test completion with suffix."""
    request_data = {
        "model": "test-model",
        "prompt": "Hello",
        "suffix": "world"
    }
    
    response = client.post("/v1/completions", json=request_data)
    assert response.status_code == 200
    
    data = response.json()
    assert data["choices"][0]["text"] == "This is a test completion."


def test_completions_with_echo(client, mock_model_manager, mock_generate):
    """Test completion with echo."""
    request_data = {
        "model": "test-model",
        "prompt": "Hello",
        "echo": True
    }
    
    response = client.post("/v1/completions", json=request_data)
    assert response.status_code == 200
    
    data = response.json()
    # With echo=True, the response should include the prompt + completion
    assert "Hello" in data["choices"][0]["text"]
    assert "This is a test completion" in data["choices"][0]["text"]


def test_completions_model_not_found(client, mock_model_manager):
    """Test completion with non-existent model."""
    mock_model_manager.list_available_models.return_value = ["other-model"]
    
    request_data = {
        "model": "test-model",
        "prompt": "Hello"
    }
    
    response = client.post("/v1/completions", json=request_data)
    assert response.status_code == 400
    data = response.json()
    assert "not found" in data["detail"]


def test_completions_invalid_model(client, mock_model_manager):
    """Test completion with invalid model."""
    mock_model_manager.validate_model.return_value = MagicMock(
        is_valid=False,
        validation_errors=["No model weights file found"]
    )
    
    request_data = {
        "model": "test-model",
        "prompt": "Hello"
    }
    
    response = client.post("/v1/completions", json=request_data)
    assert response.status_code == 400
    data = response.json()
    assert "invalid" in data["detail"]


def test_completions_error_handling(client, mock_model_manager):
    """Test error handling in completion."""
    mock_model_manager.load_model.return_value = MagicMock(
        success=False,
        error_message="Failed to load model"
    )
    
    request_data = {
        "model": "test-model",
        "prompt": "Hello"
    }
    
    response = client.post("/v1/completions", json=request_data)
    assert response.status_code == 500
    data = response.json()
    assert "Failed to load model" in data["detail"] 