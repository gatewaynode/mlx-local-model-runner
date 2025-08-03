"""
Tests for the chat completions endpoint.
"""

import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock

from mlx_openai_server.server import app
from mlx_openai_server.models.api_models import ChatMessage


@pytest.fixture
def client():
    """Create a test client."""
    return TestClient(app)


@pytest.fixture
def mock_model_manager():
    """Mock the model manager."""
    with patch('mlx_openai_server.api.chat.model_manager') as mock:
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
                tokenizer=MagicMock(
                    chat_template=None
                )
            )
        )
        
        yield mock


@pytest.fixture
def mock_generate():
    """Mock the generate function."""
    with patch('mlx_openai_server.api.chat.generate') as mock:
        mock.return_value = "This is a test response."
        yield mock


def test_root_endpoint(client):
    """Test the root endpoint."""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["message"] == "MLX OpenAI API Server"
    assert "chat_completions" in data["endpoints"]


def test_health_endpoint(client):
    """Test the health check endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["service"] == "mlx-openai-server"


def test_models_endpoint(client, mock_model_manager):
    """Test the models endpoint."""
    response = client.get("/v1/models")
    assert response.status_code == 200
    data = response.json()
    assert data["object"] == "list"
    assert len(data["data"]) >= 1  # Should have at least one model
    # Check that all models have the expected structure
    for model in data["data"]:
        assert "id" in model
        assert "object" in model
        assert "created" in model
        assert "owned_by" in model


def test_chat_completions_basic(client, mock_model_manager, mock_generate):
    """Test basic chat completion."""
    request_data = {
        "model": "test-model",
        "messages": [
            {"role": "user", "content": "Hello, how are you?"}
        ]
    }
    
    response = client.post("/v1/chat/completions", json=request_data)
    assert response.status_code == 200
    
    data = response.json()
    assert data["object"] == "chat.completion"
    assert data["model"] == "test-model"
    assert len(data["choices"]) == 1
    assert data["choices"][0]["message"]["content"] == "This is a test response."


def test_chat_completions_model_not_found(client, mock_model_manager):
    """Test chat completion with non-existent model."""
    mock_model_manager.list_available_models.return_value = ["other-model"]
    
    request_data = {
        "model": "test-model",
        "messages": [
            {"role": "user", "content": "Hello"}
        ]
    }
    
    response = client.post("/v1/chat/completions", json=request_data)
    assert response.status_code == 400
    data = response.json()
    assert "not found" in data["detail"]


def test_chat_completions_invalid_model(client, mock_model_manager):
    """Test chat completion with invalid model."""
    mock_model_manager.validate_model.return_value = MagicMock(
        is_valid=False,
        validation_errors=["No model weights file found"]
    )
    
    request_data = {
        "model": "test-model",
        "messages": [
            {"role": "user", "content": "Hello"}
        ]
    }
    
    response = client.post("/v1/chat/completions", json=request_data)
    assert response.status_code == 400
    data = response.json()
    assert "invalid" in data["detail"]


def test_chat_completions_with_parameters(client, mock_model_manager, mock_generate):
    """Test chat completion with generation parameters."""
    request_data = {
        "model": "test-model",
        "messages": [
            {"role": "user", "content": "Hello"}
        ],
        "temperature": 0.7,
        "max_tokens": 100,
        "top_p": 0.9
    }
    
    response = client.post("/v1/chat/completions", json=request_data)
    assert response.status_code == 200
    
    # Verify generate was called (parameters are logged but not passed to generate function)
    mock_generate.assert_called_once()
    # Note: We don't pass generation parameters to MLX-LM generate function
    # as it doesn't support them directly


def test_chat_completions_multiple_messages(client, mock_model_manager, mock_generate):
    """Test chat completion with multiple messages."""
    request_data = {
        "model": "test-model",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
            {"role": "user", "content": "How are you?"}
        ]
    }
    
    response = client.post("/v1/chat/completions", json=request_data)
    assert response.status_code == 200
    
    data = response.json()
    assert data["choices"][0]["message"]["content"] == "This is a test response."


def test_chat_completions_error_handling(client, mock_model_manager):
    """Test error handling in chat completion."""
    mock_model_manager.load_model.return_value = MagicMock(
        success=False,
        error_message="Failed to load model"
    )
    
    request_data = {
        "model": "test-model",
        "messages": [
            {"role": "user", "content": "Hello"}
        ]
    }
    
    response = client.post("/v1/chat/completions", json=request_data)
    assert response.status_code == 500
    data = response.json()
    assert "Failed to load model" in data["detail"] 