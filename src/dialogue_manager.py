"""Conversation flow management for the clinic appointment assistant."""

from datetime import date

from src.database import (
    TIME_SLOTS,
    create_appointment,
    get_available_slots,
    get_doctors,
)
from src.nlp import SPECIALIZATIONS, detect_intent, extract_details


_REQUIRED_FIELDS = ("patient_name", "specialization", "date")
_SPECIALIZATION_QUESTION = (
    "Which doctor specialization do you need? Available options: "
    f"{', '.join(SPECIALIZATIONS)}."
)
WELCOME_MESSAGE = (
    'Hi, welcome to "Clinic-appointment-assistant"! '
    "I can help you book appointments."
)
_QUESTIONS = {
    "patient_name": "May I know your name?",
    "specialization": _SPECIALIZATION_QUESTION,
    "date": "Which date would you prefer? Use YYYY-MM-DD or say today/tomorrow.",
}
_TIME_PROMPT = (
    "That time format or slot is invalid. Available slots: {slots}. "
    "Please choose one of these times."
)


def new_conversation_state():
    """Return the minimal mutable state required for one conversation."""
    return {"booking": {}, "booking_status": "idle", "options": []}


def _cancel(state):
    state["booking"] = {}
    state["booking_status"] = "idle"
    state["options"] = []
    return "Your pending appointment request has been cancelled."


def _collect_booking(state):
    booking = state["booking"]
    state["options"] = []
    missing = [field for field in _REQUIRED_FIELDS if not booking.get(field)]
    if missing:
        if missing[0] == "specialization":
            state["options"] = list(SPECIALIZATIONS)
        return _QUESTIONS[missing[0]]

    try:
        selected_date = date.fromisoformat(booking["date"])
    except (TypeError, ValueError):
        booking.pop("date", None)
        return "Please enter a valid date in YYYY-MM-DD format."

    if selected_date < date.today():
        booking.pop("date", None)
        return "That date is in the past. Please provide a future date."

    doctors = get_doctors(booking["specialization"])
    if not doctors:
        booking.pop("specialization", None)
        return "We don't have that specialization. " + _SPECIALIZATION_QUESTION

    doctor = doctors[0]
    available = get_available_slots(doctor[0], booking["date"])
    if not available:
        booking.pop("date", None)
        booking.pop("time", None)
        return "No slots are available on that date. Please choose another date."

    if "time" not in booking:
        state["options"] = available
        return (
            f"Available slots for {doctor[1]} on {booking['date']}: "
            f"{', '.join(available)}. Please choose a time."
        )

    if booking["time"] not in TIME_SLOTS:
        booking.pop("time", None)
        state["options"] = available
        return _TIME_PROMPT.format(slots=", ".join(available))

    if booking["time"] not in available:
        booking.pop("time", None)
        state["options"] = available
        return (
            "That slot is unavailable. Available slots: "
            f"{', '.join(available)}. Which one would you prefer?"
        )

    booking["doctor_id"] = doctor[0]
    booking["doctor_name"] = doctor[1]
    state["booking_status"] = "confirm"
    return (
        "Please review your appointment request:\n\n"
        f"Patient: {booking['patient_name']}\n\n"
        f"Doctor: {doctor[1]}\n\n"
        f"Specialization: {booking['specialization']}\n\n"
        f"Date: {booking['date']}\n\n"
        f"Time: {booking['time']}\n\n"
        "Reply YES to confirm or NO to cancel."
    )


def respond(message, state):
    """Process one user turn and update the supplied conversation state."""
    if not isinstance(message, str) or not message.strip():
        return "Please enter a message so I can help."

    text = message.strip()
    lowered = text.lower()
    booking = state["booking"]
    status = state["booking_status"]
    intent = detect_intent(text)
    details = extract_details(text)

    if intent == "cancel" or (
        status == "confirm" and lowered in {"no", "nope"}
    ):
        return _cancel(state)

    if status == "confirm":
        if lowered in {"yes", "confirm", "yes please"}:
            booking_id = create_appointment(
                booking["patient_name"],
                booking["doctor_id"],
                booking["date"],
                booking["time"],
            )
            state["booking"] = {}
            state["booking_status"] = "idle"
            state["options"] = []
            if booking_id:
                return (
                    "Your appointment request is confirmed in the demo "
                    "schedule.\n\n"
                    f"Reference ID: CLN{booking_id:04d}\n\n"
                    "Thank you for using the Clinic Appointment Assistant."
                )
            return (
                "Sorry, this time was just taken in the demo schedule. "
                "Please choose another available time."
            )

        # Any other response during confirmation is treated as a correction.
        booking.update(details)
        state["booking_status"] = "collecting"
        return _collect_booking(state)

    if status == "idle" and intent == "search":
        doctors = get_doctors(details.get("specialization"))
        if not doctors:
            return "Sorry, no doctors were found for that specialization."
        result = "Here are the clinicians listed in our directory:\n\n"
        return result + "\n".join(
            f"- {doctor[1]} — {doctor[2]}" for doctor in doctors
        )

    if status == "idle" and intent == "book":
        state["booking"] = {}
        state["booking_status"] = "collecting"
        booking = state["booking"]
        status = "collecting"

    if status == "collecting":
        booking.update(details)
        return _collect_booking(state)

    return WELCOME_MESSAGE
