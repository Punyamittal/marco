from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_infer() -> None:
    response = client.post("/infer", json={"text": "Write Python function for factorial"})
    assert response.status_code == 200
    body = response.json()
    assert body["packet"]["tag"] in {"code", "math", "factual", "general"}
    assert len(body["outputs"]) > 0
    assert body["routing_trace"] is not None
    assert body["explanation"] is not None


def test_feedback() -> None:
    response = client.post(
        "/feedback",
        json={
            "text": "What is the capital of India?",
            "user_feedback": 1.0,
            "use_learned_router": True,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert "reward" in body
    assert "updated_router_bias" in body
    assert body["feedback_events_seen"] >= 1


def test_phase_status() -> None:
    response = client.get("/phase-status")
    assert response.status_code == 200
    body = response.json()
    assert body["phase"] == 5
    assert len(body["enabled_features"]) >= 5
