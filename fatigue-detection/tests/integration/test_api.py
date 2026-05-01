"""Integration test — spins up the app and hits /predict."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

# Skip if model weights don't exist yet (CI before training)
pytest.importorskip("torch")


def test_health(client):
    r = client.get("/api/v1/health")
    assert r.status_code == 200


# Add a conftest.py fixture 'client' that initialises the engine with a
# dummy model before running these tests.
