"""Input guardrails for this clinic-information demonstration."""

import re


_MEDICAL_ADVICE_PATTERNS = (
    r"\bdiagnos(?:e|is|ing)\b",
    r"\bsymptoms?\b",
    r"\bdosage\b|\bdose\b",
    r"\bprescription\b|\bmedications?\b|\bwhich medicine\b",
    r"\bside effects?\b",
    r"\bwhat treatment\b|\btreatment for\b",
    r"\bshould i take\b",
)


def validate_user_message(message, max_characters=1000):
    """Return a user-facing error when input is empty or too long."""
    if not isinstance(message, str) or not message.strip():
        return "Please enter a message so I can help."
    if len(message) > max_characters:
        return (
            f"Please keep your message under {max_characters} characters "
            "and try again."
        )
    return None


def medical_advice_response(message):
    """Decline diagnosis/treatment requests outside the assistant's scope."""
    if any(re.search(pattern, message, re.IGNORECASE) for pattern in _MEDICAL_ADVICE_PATTERNS):
        return (
            "I can only help with the clinic directory and "
            "simulated appointments, not diagnosis or treatment. Please "
            "contact a qualified healthcare professional for medical advice."
        )
    return None
