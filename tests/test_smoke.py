"""Test de humo: la app arranca en modo mock.

Cada punto tiene sus pruebas: `test_extractor.py`, `test_rag.py` y `test_agent.py`.
"""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_triage_mock():
    r = client.post("/triage", json={"text": "Mi paquete TR-100200 no ha llegado"})
    assert r.status_code == 200
    assert r.json()["tipo"] == "retraso"
