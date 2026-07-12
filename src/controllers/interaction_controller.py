from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from src.schemas import InteractionLogCreate
from src.services.interaction_service import InteractionService
from src.utils.db import get_db

router = APIRouter()


class InteractionNoteInput(BaseModel):
    """
    The user only ever types a raw note. `current` is optional context —
    the frontend should send the form's current state here so that fields
    already filled in from earlier turns aren't lost when a later note
    doesn't repeat them.
    """
    note: str
    current: InteractionLogCreate | None = None


@router.get("/health")
def health_check():
    return {
        "status": "ok",
        "message": "Welcome to HCP Logger Interaction Platform",
    }


@router.post("/interactions/from-note", status_code=201)
def create_interaction_from_note(payload: InteractionNoteInput, db: Session = Depends(get_db)):
    """
    Minimal endpoint — the user only supplies a raw note. Every structured
    field (hcpName, interactionType, sentiment, samples, followUps, etc.)
    is filled in entirely by the LLM's tool call. `current`, if provided,
    carries forward whatever the form already has so multi-turn notes
    don't erase earlier extracted fields.
    """
    base = payload.current or InteractionLogCreate(
        hcpName="",
        interactionType="",
        date="",
        time="",
        attendees="",
        topics="",
        materials="",
        outcomes="",
        sentiment="",
        samples=[],
        followUps=[],
        chatInput="",
        messages=[],
    )
    draft_input = base.model_copy(update={"chatInput": payload.note})
    service = InteractionService(db=db)
    return service.create_interaction(draft_input)


@router.get("/interactions")
def list_interactions(db: Session = Depends(get_db)):
    service = InteractionService(db=db)
    return service.list_interactions()  