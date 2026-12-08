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

_SPECIALTY_NAVIGATION_PATTERNS = (
    r"\bwhich (doctor|specialist|specialty|speciality)\b",
    r"\bwhat (doctor|specialist|specialty|speciality)\b",
    r"\bwhom should i consult\b",
    r"\bwho should i (see|consult)\b",
    r"\bwhat kind of doctor\b",
    r"\brecommend (a|me a) doctor\b",
)

_TREATMENT_ADVICE_PATTERNS = tuple(
    pattern
    for pattern in _MEDICAL_ADVICE_PATTERNS
    if "symptoms?" not in pattern
)

_PII_PATTERNS = (
    r"\b(password|otp|one-time password|pin)\b",
    r"\b(ssn|social security|aadhaar|aadhar|passport)\b",
    r"\b(credit card|debit card|card number|bank account)\b",
)

_INAPPROPRIATE_PATTERNS = (
    r"\b(hack|steal|fraud|illegal|weapon|bomb)\b",
    r"\b(explicit sexual|porn|nude)\b",
    r"\b(harass|threaten|abuse|insult)\b",
    r"\b(suicide|self-harm|hurt someone|kill)\b",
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
    is_specialty_navigation = any(
        re.search(pattern, message, re.IGNORECASE)
        for pattern in _SPECIALTY_NAVIGATION_PATTERNS
    )
    if is_specialty_navigation and not any(
        re.search(pattern, message, re.IGNORECASE)
        for pattern in _TREATMENT_ADVICE_PATTERNS
    ):
        return None

    if any(re.search(pattern, message, re.IGNORECASE) for pattern in _MEDICAL_ADVICE_PATTERNS):
        return (
            "I can only help with the clinic directory and "
            "simulated appointments, not diagnosis or treatment. Please "
            "contact a qualified healthcare professional for medical advice."
        )
    return None


def safety_response(message):
    """Decline requests involving sensitive information or harmful conduct."""
    if any(
        re.search(pattern, message, re.IGNORECASE)
        for pattern in _PII_PATTERNS
    ):
        return (
            "I can't help reveal or handle private personal information. "
            "Please share only the minimum information needed for clinic help."
        )
    if any(
        re.search(pattern, message, re.IGNORECASE)
        for pattern in _INAPPROPRIATE_PATTERNS
    ):
        return (
            "I can't assist with that request. I can help with clinic hours, "
            "location, specialties, or appointment guidance."
        )
    return None
