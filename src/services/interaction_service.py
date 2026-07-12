import json
from typing import Any

from sqlalchemy.orm import Session

from src.services.llm_service import LLMService
from src.utils.db import InteractionsLogs
from src.schemas import InteractionLogCreate


class InteractionService:
    def __init__(self, db: Session, llm_service: LLMService | None = None):
        self.db = db
        self.llm_service = llm_service or LLMService()

    def create_interaction(self, payload: InteractionLogCreate) -> dict[str, Any]:
        filled_values = self._get_filled_values(payload)
        missing_fields = filled_values.get("_missingFields", []) if filled_values else []
        filled_fields = filled_values.get("_filledFields", []) if filled_values else []

        draft_payload = self._build_interaction_payload(payload, filled_values)

        data = draft_payload.model_dump()
        data["samples"] = json.dumps(draft_payload.samples)
        data["followUps"] = json.dumps(draft_payload.followUps)
        data["chatInput"] = draft_payload.chatInput
        data["messages"] = json.dumps(draft_payload.messages)

        interaction_log = InteractionsLogs(**data)
        self.db.add(interaction_log)
        self.db.commit()
        self.db.refresh(interaction_log)

        created_record = self.serialize_interaction_log(interaction_log)
        generate_response = getattr(self.llm_service, "generate_response", None)
        if callable(generate_response):
            graph_response = generate_response(draft_payload.chatInput or draft_payload.topics)
        else:
            graph_response = {
                "messages": [
                    {
                        "role": "assistant",
                        "content": "Interaction draft generated successfully",
                    }
                ]
            }

        response = dict(created_record)
        response["saved"] = created_record
        response["graph"] = graph_response
        response["missingFields"] = missing_fields
        response["filledFields"] = filled_fields
        return response

    def _get_filled_values(self, payload: InteractionLogCreate) -> dict[str, Any] | None:
        if hasattr(self.llm_service, "generate_interaction_draft"):
            return self.llm_service.generate_interaction_draft(payload)
        return None

    def _build_interaction_payload(
        self, payload: InteractionLogCreate, filled_values: dict[str, Any] | None
    ) -> InteractionLogCreate:
        if filled_values is not None:
            return InteractionLogCreate(
                hcpName=filled_values.get("hcpName") or payload.hcpName or "",
                interactionType=filled_values.get("interactionType") or payload.interactionType or "",
                date=filled_values.get("date") or payload.date or "",
                time=filled_values.get("time") or payload.time or "",
                attendees=filled_values.get("attendees") or payload.attendees or "",
                topics=filled_values.get("topics") or payload.topics or "",
                materials=filled_values.get("materials") or payload.materials or "",
                outcomes=filled_values.get("outcomes") or payload.outcomes or "",
                sentiment=filled_values.get("sentiment") or payload.sentiment or "",
                samples=self._merge_items(
                    self._normalize_list(payload.samples, None),
                    self._normalize_list(filled_values.get("samples"), None),
                ),
                followUps=self._merge_items(
                    self._normalize_followups(payload.followUps, None),
                    self._normalize_followups(filled_values.get("followUps"), None),
                ),
                chatInput=filled_values.get("chatInput") or payload.chatInput or "",
                messages=self._prefer_existing_messages(
                    self._normalize_messages(payload.messages, None),
                    self._normalize_messages(filled_values.get("messages"), None),
                ),
            )

        return payload

    def list_interactions(self) -> list[dict[str, Any]]:
        logs = self.db.query(InteractionsLogs).all()
        return [self.serialize_interaction_log(log) for log in logs]

    @staticmethod
    def _prefer_existing_messages(existing_messages: Any, new_messages: Any) -> list[dict[str, Any]]:
        if existing_messages:
            return existing_messages
        return new_messages if isinstance(new_messages, list) else []

    @staticmethod
    def _merge_items(existing_items: Any, new_items: Any) -> list[Any]:
        combined: list[Any] = []
        seen: set[str] = set()

        for item in [*(existing_items or []), *(new_items or [])]:
            if isinstance(item, str):
                value = item.strip()
                if not value or value in seen:
                    continue
                seen.add(value)
                combined.append(value)
            elif isinstance(item, dict):
                signature = json.dumps(item, sort_keys=True)
                if signature in seen:
                    continue
                seen.add(signature)
                combined.append(item)
            else:
                value = str(item)
                if not value or value in seen:
                    continue
                seen.add(value)
                combined.append(value)

        return combined

    @staticmethod
    def _normalize_followups(llm_followups: Any, fallback_followups: Any) -> list[dict[str, Any]]:
        items = llm_followups if llm_followups is not None else fallback_followups
        if not items:
            return []

        normalized: list[dict[str, Any]] = []
        for item in items:
            if isinstance(item, dict):
                normalized.append({
                    "description": item.get("description") or item.get("text") or "",
                    "dueDate": item.get("dueDate") or item.get("date") or "",
                    "type": item.get("type") or "other",
                    "done": bool(item.get("done", False)),
                })
            elif isinstance(item, str):
                normalized.append({
                    "description": item,
                    "dueDate": "",
                    "type": "other",
                    "done": False,
                })
        return normalized

    @staticmethod
    def _normalize_list(llm_items: Any, fallback_items: Any) -> list[Any]:
        items = llm_items if llm_items is not None else fallback_items
        return items if isinstance(items, list) else []

    @staticmethod
    def _normalize_messages(llm_messages: Any, fallback_messages: Any) -> list[dict[str, Any]]:
        messages = llm_messages if llm_messages is not None else fallback_messages
        if not messages:
            return []
        if isinstance(messages, list):
            normalized: list[dict[str, Any]] = []
            for message in messages:
                if isinstance(message, dict):
                    normalized.append({
                        key: value
                        for key, value in message.items()
                        if key in {"role", "content", "text"}
                    })
                else:
                    normalized.append({"role": "assistant", "content": str(message)})
            return normalized
        return []

    @staticmethod
    def serialize_interaction_log(log: InteractionsLogs) -> dict[str, Any]:
        return {
            "id": log.id,
            "hcpName": log.hcpName,
            "interactionType": log.interactionType,
            "date": log.date,
            "time": log.time,
            "attendees": log.attendees,
            "topics": log.topics,
            "materials": log.materials,
            "outcomes": log.outcomes,
            "sentiment": log.sentiment,
            "samples": json.loads(log.samples) if log.samples else [],
            "followUps": json.loads(log.followUps) if log.followUps else [],
            "chatInput": log.chatInput or "",
            "messages": json.loads(log.messages) if log.messages else [],
        }