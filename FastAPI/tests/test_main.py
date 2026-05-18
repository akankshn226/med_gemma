import os
import sys
import pytest
from fastapi.testclient import TestClient

# Add parent directory to sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Set environment variable to skip actual model loading
os.environ["TEST_ENVIRONMENT"] = "true"

from main import app, sessions

client = TestClient(app)

@pytest.fixture(autouse=True)
def clear_sessions():
    """Clear sessions dictionary before each test to ensure isolation."""
    sessions.clear()
    yield
    sessions.clear()


def test_chat_new_session_initializes():
    """Test that chatting with a new user ID initializes the system prompt and history."""
    response = client.post(
        "/chat",
        data={"user_id": "test_user", "message": "Hello, I have a headache."}
    )
    assert response.status_code == 200
    assert response.json() == {"reply": "Mock response for internal test"}
    
    # Verify session was created
    assert "test_user" in sessions
    history = sessions["test_user"]
    assert len(history) == 3  # System prompt, User message, Assistant reply
    assert history[0]["role"] == "system"
    assert history[1]["role"] == "user"
    assert history[1]["content"][0]["text"] == "Hello, I have a headache."
    assert history[2]["role"] == "assistant"
    assert history[2]["content"][0]["text"] == "Mock response for internal test"


def test_chat_existing_session_appends():
    """Test that subsequent messages append to the existing history."""
    client.post("/chat", data={"user_id": "test_user", "message": "First message"})
    client.post("/chat", data={"user_id": "test_user", "message": "Second message"})
    
    history = sessions["test_user"]
    assert len(history) == 5  # System, User1, Assistant1, User2, Assistant2
    assert history[3]["role"] == "user"
    assert history[3]["content"][0]["text"] == "Second message"


def test_generate_report_no_history():
    """Test generating a report for a user with no history."""
    response = client.post("/generate-report", data={"user_id": "unknown_user"})
    assert response.status_code == 200
    assert response.json() == {"soap_report": "Mock SOAP Report"}


def test_generate_report_with_history():
    """Test integration flow: send chat then generate report."""
    client.post("/chat", data={"user_id": "patient123", "message": "I feel dizzy."})
    
    response = client.post("/generate-report", data={"user_id": "patient123"})
    assert response.status_code == 200
    assert response.json() == {"soap_report": "Mock SOAP Report"}
    
    history = sessions["patient123"]
    assert len(history) == 3
    assert history[-1]["role"] == "assistant"
