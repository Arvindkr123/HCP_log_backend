import json
import os
import re
from datetime import datetime
from typing import Any

from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field, field_validator
from typing_extensions import TypedDict

from src.schemas import InteractionLogCreate

# HTML <input type="date"> requires exactly YYYY-MM-DD, and
# <input type="time"> requires 24-hour HH:MM. If the LLM returns anything
# else, the browser silently shows the field as empty. These formats cover
# what Groq models commonly produce; anything unparseable falls back to the
# caller-supplied default (usually "today"/"now").
_DATE_FORMATS = ["%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y", "%B %d, %Y", "%b %d, %Y", "%m-%d-%Y"]
_TIME_FORMATS = ["%H:%M", "%I:%M %p", "%I:%M%p", "%I %p", "%H:%M:%S"]


def _normalize_date(value: str, default: str) -> str:
    value = (value or "").strip()
    if not value:
        return default
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(value, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return default


def _normalize_time(value: str, default: str) -> str:
    value = (value or "").strip()
    if not value:
        return default
    for fmt in _TIME_FORMATS:
        try:
            return datetime.strptime(value, fmt).strftime("%H:%M")
        except ValueError:
            continue
    return default


# Groq/Llama models sometimes write a placeholder instead of a true empty
# value — e.g. "not mentioned" for a text field, or the literal string "[]"
# for an array field (as opposed to an actual empty JSON array). Both look
# "non-empty" to a plain truthiness check, so they slip past validation and
# get saved as garbage. Treat all of these as equivalent to empty.
_EMPTY_PLACEHOLDERS = {
    "", "n/a", "na", "none", "null", "unknown", "not mentioned",
    "not specified", "not provided", "not stated", "no information",
    "not applicable", "[]", "{}", "no data", "nothing", "no",
}


def _is_placeholder_empty(value: Any) -> bool:
    return isinstance(value, str) and value.strip().lower() in _EMPTY_PLACEHOLDERS


def _try_parse_json_array(value: str) -> list | None:
    """If the model wrote a JSON array *as a string* (e.g. '["a","b"]'),
    parse it into a real list instead of treating the whole string as a
    single garbage list item."""
    try:
        parsed = json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return None
    return parsed if isinstance(parsed, list) else None


def _normalize_date_optional(value: str) -> str:
    """Like _normalize_date, but for fields where an unparseable/missing
    value should just stay blank rather than defaulting to today (e.g. a
    follow-up's due date — no date is legitimately fine there)."""
    value = (value or "").strip()
    if not value or _is_placeholder_empty(value):
        return ""
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(value, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return ""


_VALID_FOLLOWUP_TYPES = {"call", "email", "meeting", "sample_drop", "other"}

_VALID_INTERACTION_TYPES = {"meeting", "call", "email", "virtual", "other"}
_INTERACTION_TYPE_SYNONYMS = {
    "visit": "meeting", "in-person": "meeting", "in person": "meeting",
    "conference": "meeting", "meeting in person": "meeting",
    "phone call": "call", "phone": "call",
    "video call": "virtual", "video": "virtual", "zoom": "virtual", "teams": "virtual",
}


def _normalize_interaction_type(value: str) -> str:
    """The frontend <select> only has 5 fixed options. The LLM will
    sometimes write a synonym ('visit', 'phone call') that doesn't match
    any <option value=...>, silently rendering as blank. Map known
    synonyms and fall back to 'other' for anything unrecognized."""
    v = (value or "").strip().lower()
    if not v:
        return ""
    if v in _VALID_INTERACTION_TYPES:
        return v
    return _INTERACTION_TYPE_SYNONYMS.get(v, "other")


_WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def _resolve_today_tomorrow(text: str, reference: datetime) -> str | None:
    """LLMs are unreliable at relative-date arithmetic. Resolve the
    unambiguous cases ('today'/'tomorrow') deterministically in Python
    rather than trusting the model's own math, since this directly
    determines the top-level interaction `date`."""
    t = (text or "").lower()
    if "tomorrow" in t:
        from datetime import timedelta
        return (reference + timedelta(days=1)).strftime("%Y-%m-%d")
    if "today" in t or "this morning" in t or "this afternoon" in t:
        return reference.strftime("%Y-%m-%d")
    return None


def _resolve_relative_weekday_or_offset(text: str, reference: datetime) -> str | None:
    """Resolves phrases like 'next Tuesday' / 'in 3 days' / 'in 2 weeks'
    found in the raw note, for use as a follow-up's due date. Computed in
    Python instead of asked of the LLM, since the model got this wrong in
    testing (miscounted 'next Tuesday' by a full week)."""
    from datetime import timedelta

    t = (text or "").lower()

    match = re.search(r"\bnext (monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", t)
    if match:
        target = _WEEKDAYS.index(match.group(1))
        days_ahead = (target - reference.weekday()) % 7
        if days_ahead == 0:
            days_ahead = 7
        return (reference + timedelta(days=days_ahead)).strftime("%Y-%m-%d")

    match = re.search(r"\bin (\d+) day", t)
    if match:
        return (reference + timedelta(days=int(match.group(1)))).strftime("%Y-%m-%d")

    match = re.search(r"\bin (\d+) week", t)
    if match:
        return (reference + timedelta(weeks=int(match.group(1)))).strftime("%Y-%m-%d")

    return None


# ---------------------------------------------------------------------------
# 1. Define the extraction target as a tool schema.
#    Forcing the model to call this tool is far more reliable than asking
#    it to "return only JSON" and regex-scraping the response.
#
#    NOTE: Groq validates tool-call arguments against the JSON schema
#    server-side and returns a 400 (tool_use_failed) if they don't match.
#    In practice, when there's nothing to put in an array field, some
#    Groq models emit "" instead of []. To avoid hard failures we accept
#    "list OR string" on those fields and normalize to a list ourselves
#    via a validator, instead of forcing a strict array type the model
#    might violate.
# ---------------------------------------------------------------------------
class InteractionLogExtraction(BaseModel):
    """Structured HCP (Healthcare Professional) interaction log."""

    hcpName: str = Field(default="", description="Name of the HCP the rep interacted with")
    interactionType: str = Field(
        default="",
        description="One of: meeting, call, email, virtual, other. Use 'meeting' for any in-person visit.",
    )
    date: str = Field(
        default="", description="Date of the interaction in strict YYYY-MM-DD format only"
    )
    time: str = Field(
        default="", description="Time of the interaction in strict 24-hour HH:MM format only"
    )
    attendees: str = Field(default="", description="People present at the interaction")
    topics: str = Field(default="", description="Topics discussed during the interaction")
    materials: str = Field(default="", description="Materials or collateral shared")
    outcomes: str = Field(default="", description="Outcomes or decisions from the interaction")
    sentiment: str = Field(default="", description="Overall sentiment, e.g. positive/neutral/negative")
    samples: list[str] | str = Field(
        default_factory=list,
        description="Product samples provided, if any. Use [] if none, never an empty string.",
    )
    followUps: list[dict] | str = Field(
        default_factory=list,
        description=(
            "List of follow-up actions, each as an object: "
            "{'description': str, 'dueDate': 'YYYY-MM-DD or empty string', "
            "'type': one of 'call'/'email'/'meeting'/'sample_drop'/'other'}. "
            "If the note mentions a relative date (e.g. 'next Tuesday'), "
            "resolve it to an absolute YYYY-MM-DD date using today's date "
            "given in the prompt. Use [] if there are no follow-ups, never "
            "an empty string."
        ),
    )
    chatInput: str = Field(default="", description="Concise summary of the raw note")
    messages: list[dict] | str = Field(
        default_factory=list,
        description=(
            "Conversation turns as a list of {'role': ..., 'content': ...}. "
            "Use [] if none, never an empty string."
        ),
    )

    @field_validator("samples", mode="after")
    @classmethod
    def _coerce_str_list(cls, value: list[str] | str) -> list[str]:
        if isinstance(value, str):
            value = value.strip()
            if not value or _is_placeholder_empty(value):
                return []
            parsed = _try_parse_json_array(value)
            if parsed is not None:
                return [str(item) for item in parsed if not _is_placeholder_empty(item)]
            return [value]
        return [item for item in value if not _is_placeholder_empty(item)]

    @field_validator("followUps", mode="after")
    @classmethod
    def _coerce_followups(cls, value: list[dict] | str) -> list[dict]:
        if isinstance(value, str):
            value = value.strip()
            if not value or _is_placeholder_empty(value):
                return []
            parsed = _try_parse_json_array(value)
            value = parsed if parsed is not None else [{"description": value, "dueDate": "", "type": "other"}]

        if not isinstance(value, list):
            return []

        cleaned: list[dict] = []
        for item in value:
            if isinstance(item, dict):
                description = item.get("description") or item.get("text") or ""
                if _is_placeholder_empty(description):
                    continue
                due_date = item.get("dueDate") or item.get("date") or ""
                if _is_placeholder_empty(due_date):
                    due_date = ""
                follow_type = str(item.get("type") or "other").strip().lower()
                if follow_type not in _VALID_FOLLOWUP_TYPES:
                    follow_type = "other"
                cleaned.append({"description": description, "dueDate": due_date, "type": follow_type})
            elif isinstance(item, str) and not _is_placeholder_empty(item):
                cleaned.append({"description": item, "dueDate": "", "type": "other"})
        return cleaned

    @field_validator("messages", mode="after")
    @classmethod
    def _coerce_messages(cls, value: list[dict] | str) -> list[dict]:
        if isinstance(value, str):
            value = value.strip()
            if not value or _is_placeholder_empty(value):
                return []
            parsed = _try_parse_json_array(value)
            if parsed is not None:
                return parsed
            return [{"role": "assistant", "content": value}]
        return value


@tool("fill_hcp_interaction_log", args_schema=InteractionLogExtraction)
def fill_hcp_interaction_log(**kwargs: Any) -> dict[str, Any]:
    """
    Fill and return a structured HCP interaction log.
    Call this tool with every field populated from the note, using
    empty strings/arrays for anything not mentioned.
    """
    return kwargs


class State(TypedDict):
    messages: list[Any]
    extracted: dict[str, Any]


class LLMService:
    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        self._llm = None
        self._tools = [fill_hcp_interaction_log]
        self._graph = self._build_graph()

    # -- LLM setup ----------------------------------------------------------
    def _get_llm(self):
        if self._llm is None:
            if not os.getenv("GROQ_API_KEY"):
                raise RuntimeError("GROQ_API_KEY is not configured")
            base_llm = ChatGroq(model=self.model_name)
            # Force the model to always call the extraction tool.
            self._llm = base_llm.bind_tools(
                self._tools, tool_choice="fill_hcp_interaction_log"
            )
        return self._llm

    # -- Graph ----------------------------------------------------------
    def _build_graph(self):
        graph_builder = StateGraph(State)
        graph_builder.add_node("llmchatbot", self._chatbot)
        graph_builder.add_node("tools", ToolNode(self._tools))
        graph_builder.add_node("collect", self._collect_extracted)

        graph_builder.add_edge(START, "llmchatbot")
        graph_builder.add_edge("llmchatbot", "tools")
        graph_builder.add_edge("tools", "collect")
        graph_builder.add_edge("collect", END)
        return graph_builder.compile()

    def _chatbot(self, state: State):
        messages = state["messages"]
        try:
            response = self._get_llm().invoke(messages)
            return {"messages": messages + [response]}
        except Exception as exc:
            # Groq validates tool-call args against the JSON schema and can
            # 400 if the model slips up (e.g. sends "" instead of []).
            # Give it one retry with an explicit correction before giving up.
            if "tool_use_failed" in str(exc) or "tool call validation failed" in str(exc):
                correction = HumanMessage(
                    content=(
                        "Your previous tool call failed schema validation: "
                        f"{exc}\n"
                        "Call `fill_hcp_interaction_log` again. For samples, "
                        "followUps, and messages, you MUST send a JSON array "
                        "(e.g. [] when empty), never an empty string."
                    )
                )
                try:
                    retry_messages = messages + [correction]
                    response = self._get_llm().invoke(retry_messages)
                    return {"messages": retry_messages + [response]}
                except Exception as retry_exc:
                    raise RuntimeError(
                        f"LangGraph could not reach the LLM service after retry: {retry_exc}"
                    ) from retry_exc
            raise RuntimeError(f"LangGraph could not reach the LLM service: {exc}") from exc

    def _collect_extracted(self, state: State) -> dict[str, Any]:
        """Pull the arguments out of the tool call/tool result, in order."""
        for msg in reversed(state["messages"]):
            if isinstance(msg, ToolMessage):
                content = msg.content
                if isinstance(content, str):
                    try:
                        content = json.loads(content)
                    except json.JSONDecodeError:
                        content = {}
                return {"extracted": content if isinstance(content, dict) else {}}
        return {"extracted": {}}

    # -- Public API ----------------------------------------------------------
    def generate_response(self, prompt: str) -> dict[str, Any]:
        return self._graph.invoke({"messages": [HumanMessage(content=prompt)], "extracted": {}})

    def generate_interaction_draft(self, payload: InteractionLogCreate) -> dict[str, Any]:
        today_str = datetime.now().strftime("%Y-%m-%d")
        now_str = datetime.now().strftime("%H:%M")

        prompt = f"""
You are an assistant that converts a short interaction note into a structured
CRM interaction log for a healthcare professional (HCP).

The fields below represent what is ALREADY known about this interaction
(from earlier turns in the conversation, if any). Treat this as the current
draft, not a blank slate — do not blank out a field just because this note
doesn't repeat it.

Current known state:
{payload.model_dump_json(indent=2)}

New note from the user (this is the primary source to extract from):
{payload.chatInput}

Call the `fill_hcp_interaction_log` tool with the complete, updated set of
fields:
- If the new note gives a value for a field, use that value (it takes
  priority over the current known state).
- If the new note doesn't mention a field, but the current known state
  already has a value for it, repeat that existing value back — do not
  clear it.
- If a field is genuinely unknown in both, pass an empty string or empty
  array.

Rules:
- Keep values concise and factual.
- Summarize the new note into chatInput and break it into messages
  (role + content).
- Always call the tool exactly once with the complete set of fields.
- `date` MUST be strict YYYY-MM-DD, and refers to WHEN THE INTERACTION
  ITSELF happened (e.g. "today" in the note = {today_str}). This is a
  completely separate field from any follow-up's due date — never copy a
  follow-up date into this field.
- `time` MUST be strict 24-hour HH:MM. If no time is mentioned anywhere,
  use the current time: {now_str}.
- For `followUps`, resolve any relative date (e.g. "next Tuesday",
  "in two weeks") to an absolute YYYY-MM-DD date, using {today_str} as
  today's date for the calculation.
- `samples`, `followUps`, and `messages` are JSON arrays. If there is
  nothing to put in one of them, send an empty array [], never an empty
  string "".
- NEVER write placeholder text like "not mentioned", "N/A", "unknown", or
  "none" into a field. If a field is unknown, use a true empty string ""
  (or empty array [] for list fields) instead.
"""

        try:
            result = self._graph.invoke(
                {"messages": [HumanMessage(content=prompt)], "extracted": {}}
            )
            data = result.get("extracted", {}) or {}
        except Exception:
            data = {}

        # The LLM's tool-call output is the source of truth: the whole point
        # of this flow is that the user only supplies a raw note (chatInput)
        # and everything else is derived. `payload` is only used as a
        # fallback for whatever the LLM failed to extract (e.g. if the
        # tool call errored out entirely and `data` came back empty).
        def pick_scalar(key: str) -> str:
            value = data.get(key)
            if isinstance(value, str) and value.strip() and not _is_placeholder_empty(value):
                return value
            fallback = getattr(payload, key, "") or ""
            return fallback if not _is_placeholder_empty(fallback) else ""

        def pick_list(key: str) -> list:
            value = data.get(key)
            if isinstance(value, list):
                cleaned = [v for v in value if not _is_placeholder_empty(v)]
                if cleaned:
                    return cleaned
            fallback = getattr(payload, key, None)
            if isinstance(fallback, list):
                return [v for v in fallback if not _is_placeholder_empty(v)]
            return []

        normalized = {
            "hcpName": pick_scalar("hcpName"),
            "interactionType": pick_scalar("interactionType"),
            "date": pick_scalar("date"),
            "time": pick_scalar("time"),
            "attendees": pick_scalar("attendees"),
            "topics": pick_scalar("topics"),
            "materials": pick_scalar("materials"),
            "outcomes": pick_scalar("outcomes"),
            "sentiment": pick_scalar("sentiment"),
            "samples": pick_list("samples"),
            "followUps": pick_list("followUps"),
            "chatInput": pick_scalar("chatInput") or payload.chatInput or "",
            "messages": pick_list("messages"),
        }

        if not normalized["messages"] and normalized["chatInput"] and not getattr(payload, "messages", None):
            normalized["messages"] = [{"role": "user", "content": normalized["chatInput"]}]

        # Guarantee date/time are always in the exact format native HTML
        # date/time inputs require, regardless of what the LLM actually
        # returned (defense in depth against format drift).
        normalized["date"] = _normalize_date(normalized["date"], today_str)
        normalized["time"] = _normalize_time(normalized["time"], now_str)
        normalized["interactionType"] = _normalize_interaction_type(normalized["interactionType"])

        # Deterministic overrides: don't trust the LLM's own date math.
        # If the raw note unambiguously says "today"/"tomorrow", that
        # settles the interaction date regardless of what the model
        # computed elsewhere (it has a tendency to conflate this with a
        # follow-up's due date).
        today_override = _resolve_today_tomorrow(payload.chatInput, datetime.now())
        if today_override:
            normalized["date"] = today_override

        # Enforce the same strict date format on each follow-up's due date
        # (defense in depth — the prompt already asks for this, but the
        # model won't always comply). Unparseable/absent dates stay blank
        # rather than defaulting to today, since a follow-up with no due
        # date is legitimate.
        normalized["followUps"] = [
            {**item, "dueDate": _normalize_date_optional(item.get("dueDate", ""))}
            for item in normalized.get("followUps", [])
            if isinstance(item, dict)
        ]

        # If the raw note contains an explicit relative-date phrase for a
        # follow-up ("next Tuesday", "in 2 weeks"), resolve it ourselves —
        # LLM date arithmetic is unreliable enough that trusting it caused
        # off-by-a-week errors in testing.
        followup_date_override = _resolve_relative_weekday_or_offset(payload.chatInput, datetime.now())
        if followup_date_override and normalized["followUps"]:
            normalized["followUps"] = [
                {**item, "dueDate": followup_date_override} for item in normalized["followUps"]
            ]

        # If attendees weren't mentioned at all, default to the HCP
        # themselves rather than leaving it blank — remove this if you'd
        # rather attendees stay empty until explicitly stated.
        if not normalized["attendees"] and normalized["hcpName"]:
            normalized["attendees"] = normalized["hcpName"]

        # Report which fields are still empty after extraction + fallback,
        # so the caller can ask the user to fill them in manually instead
        # of silently saving an incomplete record.
        scalar_fields = [
            "hcpName", "interactionType", "date", "time",
            "attendees", "topics", "materials", "outcomes", "sentiment",
        ]
        all_fields = scalar_fields + ["samples", "followUps"]
        missing = [field for field in scalar_fields if not normalized.get(field)]
        if not normalized.get("samples"):
            missing.append("samples")
        if not normalized.get("followUps"):
            missing.append("followUps")
        normalized["_missingFields"] = missing
        normalized["_filledFields"] = [f for f in all_fields if f not in missing]

        return normalized