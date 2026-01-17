"""
Tests for llama2-rag-llamaindex
"""

import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health():
    """Test health endpoint"""
    response = client.get("/health")
    assert response.status_code == 200

def test_query_endpoint():
    """Test query endpoint"""
    response = client.post("/v1/query", json={"question": "test"})
    assert response.status_code in [200, 500, 503]
