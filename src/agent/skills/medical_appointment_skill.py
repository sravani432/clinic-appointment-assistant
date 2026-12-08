"""Skill for provider lookup and demonstration appointment scheduling."""

from src.dialogue_manager import respond
from src.nlp import detect_intent


class MedicalAppointmentSkill:
    """Route appointment and doctor-directory turns to the dialogue manager."""

    def handle(self, message, conversation_state):
        intent = detect_intent(message)
        if intent == "reschedule":
            return (
                "I can help you request a new appointment . Please enter your preferred date and time for a new appointment."
                
            )

        if (
            conversation_state["booking_status"] != "idle"
            or intent in {"book", "cancel", "greeting", "search"}
        ):
            return respond(message, conversation_state)
        return None
