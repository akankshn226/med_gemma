import os
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

os.environ["TEST_ENVIRONMENT"] = "true"

import main


@pytest.fixture(autouse=True)
def clear_sessions():
    main.sessions.clear()
    yield
    main.sessions.clear()


@pytest.fixture
def client(monkeypatch):
    mock_generator = Mock(side_effect=["When did the headache start?"])
    monkeypatch.setattr(main, "generate_ai_response", mock_generator)

    with TestClient(main.app) as test_client:
        yield test_client, mock_generator


def test_chat_creates_context_aware_session(client):
    test_client, mock_generator = client

    response = test_client.post(
        "/chat",
        data={"user_id": "patient-1", "message": "I have a headache."},
    )

    assert response.status_code == 200
    assert response.json() == {"reply": "When did the headache start?"}
    assert "patient-1" in main.sessions
    assert main.sessions["patient-1"][0]["role"] == "system"
    assert main.sessions["patient-1"][1]["role"] == "user"
    assert main.sessions["patient-1"][2]["role"] == "assistant"
    mock_generator.assert_called_once()


def test_chat_appends_existing_session(client):
    test_client, mock_generator = client
    mock_generator.side_effect = ["First reply", "Second reply"]

    test_client.post(
        "/chat",
        data={"user_id": "patient-1", "message": "I feel dizzy."},
    )
    response = test_client.post(
        "/chat",
        data={"user_id": "patient-1", "message": "It started today."},
    )

    assert response.status_code == 200
    assert response.json() == {"reply": "Second reply"}
    assert len(main.sessions["patient-1"]) == 5
    assert main.sessions["patient-1"][3]["content"][0]["text"] == (
        "It started today."
    )


def test_generate_report_uses_mocked_model(client):
    test_client, mock_generator = client
    mock_generator.side_effect = ["Intake reply", "SOAP summary"]

    test_client.post(
        "/chat",
        data={"user_id": "patient-2", "message": "I have nausea."},
    )
    response = test_client.post(
        "/generate-report",
        data={"user_id": "patient-2"},
    )

    assert response.status_code == 200
    assert response.json() == {"soap_report": "SOAP summary"}
    assert mock_generator.call_count == 2


def test_empty_chat_message_is_rejected(client):
    test_client, _ = client

    response = test_client.post(
        "/chat",
        data={"user_id": "patient-3", "message": "   "},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "message cannot be empty"
