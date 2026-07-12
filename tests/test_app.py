from pathlib import Path
import sys

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.app import app


client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200


def test_create_interaction_log():
    payload = {
        "hcpName": "Dr. Smith",
        "interactionType": "meeting",
        "date": "2026-07-11",
        "time": "14:30",
        "attendees": "Dr. Smith, Jane",
        "topics": "Product update",
        "materials": "Brochure",
        "outcomes": "Follow-up scheduled",
        "sentiment": "positive",
        "samples": ["sample A"],
        "followUps": [{"description": "Call back", "dueDate": "2026-07-20", "type": "call", "done": False}],
        "chatInput": "Discussed follow-up",
        "messages": [{"role": "user", "text": "Discussed sample"}],
    }

    response = client.post("/interactions", json=payload)
    assert response.status_code == 201
    data = response.json()
    assert data["hcpName"] == payload["hcpName"]
    assert data["interactionType"] == payload["interactionType"]
    assert data["samples"] == payload["samples"]
    assert data["followUps"] == payload["followUps"]
    assert data["chatInput"] == payload["chatInput"]
    assert data["messages"] == payload["messages"]
    assert data["id"] > 0


def test_create_interaction_auto_fills_missing_fields():
    from src.services.interaction_service import InteractionService
    from src.utils.db import SessionLocal
    from src.schemas import InteractionLogCreate

    class FakeLLMService:
        def generate_interaction_draft(self, payload):
            return {
                "hcpName": "Dr. Ada",
                "interactionType": "follow_up",
                "date": "2026-07-11",
                "time": "09:00",
                "attendees": "Dr. Ada, Nina",
                "topics": "Onboarding review",
                "materials": "Slides",
                "outcomes": "Next meeting scheduled",
                "sentiment": "positive",
                "samples": ["sample B"],
                "followUps": [{"description": "Send deck", "dueDate": "2026-07-15", "type": "email", "done": False}],
                "chatInput": "Discussed onboarding",
                "messages": [{"role": "assistant", "content": "Drafted interaction"}],
            }

    db = SessionLocal()
    try:
        service = InteractionService(db=db, llm_service=FakeLLMService())
        payload = InteractionLogCreate(
            hcpName="",
            interactionType="",
            date="",
            time="",
            attendees="",
            topics="",
            materials="",
            outcomes="",
            sentiment="",
            chatInput="Discussed onboarding with Dr. Ada",
            messages=[],
        )
        result = service.create_interaction(payload)
    finally:
        db.close()

    assert result["hcpName"] == "Dr. Ada"
    assert result["interactionType"] == "follow_up"
    assert result["topics"] == "Onboarding review"
    assert result["chatInput"] == "Discussed onboarding"


def test_create_interaction_normalizes_string_followups():
    from src.services.interaction_service import InteractionService
    from src.utils.db import SessionLocal
    from src.schemas import InteractionLogCreate

    class FakeLLMService:
        def generate_interaction_draft(self, payload):
            return {
                "hcpName": "Dr. Ada",
                "interactionType": "follow_up",
                "date": "2026-07-11",
                "time": "09:00",
                "attendees": "Dr. Ada, Nina",
                "topics": "Onboarding review",
                "materials": "Slides",
                "outcomes": "Next meeting scheduled",
                "sentiment": "positive",
                "samples": ["sample B"],
                "followUps": ["next week"],
                "chatInput": "Discussed onboarding",
                "messages": [{"role": "assistant", "content": "Drafted interaction"}],
            }

    db = SessionLocal()
    try:
        service = InteractionService(db=db, llm_service=FakeLLMService())
        payload = InteractionLogCreate(
            hcpName="",
            interactionType="",
            date="",
            time="",
            attendees="",
            topics="",
            materials="",
            outcomes="",
            sentiment="",
            chatInput="Discussed onboarding",
            messages=[],
        )
        result = service.create_interaction(payload)
    finally:
        db.close()

    assert result["followUps"][0]["description"] == "next week"
    assert result["followUps"][0]["done"] is False


def test_create_interaction_merges_new_samples_with_existing_ones():
    from src.services.interaction_service import InteractionService
    from src.utils.db import SessionLocal
    from src.schemas import InteractionLogCreate

    class FakeLLMService:
        def generate_interaction_draft(self, payload):
            return {
                "samples": ["project1", "project2"],
                "followUps": [],
                "messages": [],
            }

    db = SessionLocal()
    try:
        service = InteractionService(db=db, llm_service=FakeLLMService())
        payload = InteractionLogCreate(
            hcpName="",
            interactionType="",
            date="",
            time="",
            attendees="",
            topics="",
            materials="",
            outcomes="",
            sentiment="",
            samples=["Sample 1"],
            followUps=[],
            chatInput="add the sample likes project1 and project2",
            messages=[],
        )
        result = service.create_interaction(payload)
    finally:
        db.close()

    assert result["samples"] == ["Sample 1", "project1", "project2"]
