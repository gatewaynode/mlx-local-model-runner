"""
Tests for the embeddings endpoint.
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
    with patch('mlx_openai_server.api.embeddings.model_manager') as mock:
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


def test_embeddings_basic(client, mock_model_manager):
    """Test basic embedding generation."""
    request_data = {
        "model": "test-model",
        "input": "Hello, world!"
    }
    
    response = client.post("/v1/embeddings", json=request_data)
    assert response.status_code == 200
    
    data = response.json()
    assert data["object"] == "list"
    assert data["model"] == "test-model"
    assert len(data["data"]) == 1
    assert data["data"][0]["object"] == "embedding"
    assert len(data["data"][0]["embedding"]) == 768  # Default embedding dimension


def test_embeddings_multiple_inputs(client, mock_model_manager):
    """Test embedding generation with multiple inputs."""
    request_data = {
        "model": "test-model",
        "input": ["Hello", "World", "Test"]
    }
    
    response = client.post("/v1/embeddings", json=request_data)
    assert response.status_code == 200
    
    data = response.json()
    assert data["object"] == "list"
    assert data["model"] == "test-model"
    assert len(data["data"]) == 3
    for i, embedding_data in enumerate(data["data"]):
        assert embedding_data["object"] == "embedding"
        assert embedding_data["index"] == i
        assert len(embedding_data["embedding"]) == 768


def test_embeddings_with_parameters(client, mock_model_manager):
    """Test embedding generation with parameters."""
    request_data = {
        "model": "test-model",
        "input": "Hello",
        "encoding_format": "float",
        "dimensions": 512
    }
    
    response = client.post("/v1/embeddings", json=request_data)
    assert response.status_code == 200
    
    data = response.json()
    assert data["object"] == "list"
    assert data["model"] == "test-model"
    assert len(data["data"]) == 1


def test_embeddings_model_not_found(client, mock_model_manager):
    """Test embedding generation with non-existent model."""
    mock_model_manager.list_available_models.return_value = ["other-model"]
    
    request_data = {
        "model": "test-model",
        "input": "Hello"
    }
    
    response = client.post("/v1/embeddings", json=request_data)
    assert response.status_code == 400
    data = response.json()
    assert "not found" in data["detail"]


def test_embeddings_invalid_model(client, mock_model_manager):
    """Test embedding generation with invalid model."""
    mock_model_manager.validate_model.return_value = MagicMock(
        is_valid=False,
        validation_errors=["No model weights file found"]
    )
    
    request_data = {
        "model": "test-model",
        "input": "Hello"
    }
    
    response = client.post("/v1/embeddings", json=request_data)
    assert response.status_code == 400
    data = response.json()
    assert "invalid" in data["detail"]


def test_embeddings_error_handling(client, mock_model_manager):
    """Test error handling in embedding generation."""
    mock_model_manager.load_model.return_value = MagicMock(
        success=False,
        error_message="Failed to load model"
    )
    
    request_data = {
        "model": "test-model",
        "input": "Hello"
    }
    
    response = client.post("/v1/embeddings", json=request_data)
    assert response.status_code == 500
    data = response.json()
    assert "Failed to load model" in data["detail"]


def test_embeddings_empty_input(client, mock_model_manager):
    """Test embedding generation with empty input."""
    request_data = {
        "model": "test-model",
        "input": ""
    }
    
    response = client.post("/v1/embeddings", json=request_data)
    assert response.status_code == 200
    
    data = response.json()
    assert data["object"] == "list"
    assert len(data["data"]) == 1 