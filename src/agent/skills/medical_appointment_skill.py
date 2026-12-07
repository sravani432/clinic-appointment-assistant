"""Skill for provider lookup and demonstration appointment scheduling."""

import logging

from src.dialogue_manager import respond
from src.nlp import detect_intent
from src.services.llmservice import LLMService, LLMServiceError


logger = logging.getLogger(__name__)


class MedicalAppointmentSkill:
    """Route appointment and doctor-directory turns to the dialogue manager."""

    SYSTEM_PROMPT = (
        "You are a clinic appointment assistant. The supplied appointment "
        "workflow response is authoritative and has already been validated. "
        "Respond using only that result. Preserve all names, dates, times, "
        "specializations, available choices, and confirmation instructions "
        "exactly. Never invent availability, claim an appointment is real, "
        "or change the workflow result. Keep the response concise."
    )

    def __init__(self, llm_service=None):
        self.llm_service = (
            llm_service if llm_service is not None else LLMService()
        )

    def handle(self, message, conversation_state):
        intent = detect_intent(message)
        if intent == "reschedule":
            workflow_response = (
                "I can help with a new appointment request or cancel a "
                "pending one, but changing an existing appointment is not "
                "available in this demo yet."
            )
        elif (
            conversation_state["booking_status"] != "idle"
            or intent in {"book", "cancel", "greeting", "search"}
        ):
            workflow_response = respond(message, conversation_state)
        else:
            return None

        user_input = (
            f"User message: {message}\n\n"
            f"Validated appointment workflow response:\n{workflow_response}"
        )
        try:
            return self.llm_service.generate(self.SYSTEM_PROMPT, user_input)
        except LLMServiceError as exc:
            logger.warning("LLM service error while generating response: %s", exc)
            return workflow_response
