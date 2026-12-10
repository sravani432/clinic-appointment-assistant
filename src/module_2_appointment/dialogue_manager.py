"""Conversation flow management for the clinic appointment assistant."""

from datetime import date

from src.module_2_appointment.database import (
    TIME_SLOTS,
    create_appointment,
    get_available_slots,
    get_doctors,
)
from src.module_2_appointment.nlp import (
    SPECIALIZATIONS,
    detect_intent,
    extract_bare_patient_name,
    extract_details,
)


_REQUIRED_FIELDS = ("patient_name", "specialization", "date")
_SPECIALIZATION_QUESTION = (
    "Which specialty do you need? Available specialties: "
    f"{', '.join(SPECIALIZATIONS)}."
)
WELCOME_MESSAGE = (
    "Hello and welcome to Community Clinic. "
    "I can help you request an appointment or find clinic information."
)
FAREWELL_MESSAGE = (
    "Thank you for choosing Community Clinic. "
    "We hope you found our assistance helpful."
)
_QUESTIONS = {
    "patient_name": "What name should we use for this appointment?",
    "specialization": _SPECIALIZATION_QUESTION,
    "date": "Please select or enter your preferred appointment date.",
}
_TIME_PROMPT = (
    "Please choose a valid available time. Current options: {slots}. "
    "Which time would you prefer?"
)


def new_conversation_state():
    """Return the minimal mutable state required for one conversation."""
    return {"booking": {}, "booking_status": "idle", "options": []}


def _cancel(state):
    state["booking"] = {}
    state["booking_status"] = "idle"
    state["options"] = []
    return "Your pending appointment request has been cancelled. No booking was created."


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
        return "That date has passed. Please select a current or future date."

    doctors = get_doctors(booking["specialization"])
    if not doctors:
        booking.pop("specialization", None)
        return "That specialty is not listed. " + _SPECIALIZATION_QUESTION

    doctor = doctors[0]
    available = get_available_slots(doctor[0], booking["date"])
    if not available:
        booking.pop("date", None)
        booking.pop("time", None)
        return "No appointment times are available on that date. Please choose another date."

    if "time" not in booking:
        state["options"] = available
        return (
            f"Available appointment times for {doctor[1]} on "
            f"{booking['date']}: {', '.join(available)}. "
            "Please choose a time."
        )

    if booking["time"] not in TIME_SLOTS:
        booking.pop("time", None)
        state["options"] = available
        return _TIME_PROMPT.format(slots=", ".join(available))

    if booking["time"] not in available:
        booking.pop("time", None)
        state["options"] = available
        return (
            "That appointment time is unavailable. Available times: "
            f"{', '.join(available)}. Which time would you prefer?"
        )

    booking["doctor_id"] = doctor[0]
    booking["doctor_name"] = doctor[1]
    state["booking_status"] = "confirm"
    return (
        "**Please review your appointment request**\n\n"
        f"- **Patient:** {booking['patient_name']}\n"
        f"- **Doctor:** {doctor[1]}\n"
        f"- **Specialty:** {booking['specialization']}\n"
        f"- **Date:** {booking['date']}\n"
        f"- **Time:** {booking['time']}\n\n"
        "Reply **YES** to confirm or **NO** to cancel."
    )


def respond(message, state):
    """Process one user turn and update the supplied conversation state."""
    if not isinstance(message, str) or not message.strip():
        return "Please enter a message to continue."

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

    if intent == "greeting":
        return WELCOME_MESSAGE

    if intent == "farewell":
        return FAREWELL_MESSAGE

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
                    "**Appointment request confirmed**\n\n"
                    f"Reference number: **CLN{booking_id:04d}**\n\n"
                    "Please keep this reference number for your records."
                )
            return (
                "This time was just reserved by another request. "
                "Please choose another available time."
            )

        # Any other response during confirmation is treated as a correction.
        booking.update(details)
        state["booking_status"] = "collecting"
        return _collect_booking(state)

    if status == "idle" and intent == "search":
        doctors = get_doctors(details.get("specialization"))
        if not doctors:
            return "I couldn't find a clinician for that specialty."
        result = "Clinicians in this specialty:\n\n"
        return result + "\n".join(
            f"- {doctor[1]} — {doctor[2]}" for doctor in doctors
        )

    if status == "idle" and intent == "book":
        state["booking"] = {}
        state["booking_status"] = "collecting"
        booking = state["booking"]
        status = "collecting"

    if status == "collecting":
        if not booking.get("patient_name") and not details:
            bare_name = extract_bare_patient_name(text)
            if bare_name:
                details["patient_name"] = bare_name
        booking.update(details)
        return _collect_booking(state)

    return WELCOME_MESSAGE
