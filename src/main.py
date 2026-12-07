"""Streamlit interface for the clinic appointment assistant."""

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent.skills.medical_appointment_skill import MedicalAppointmentSkill
from src.agent.skills.medical_faq_skill import MedicalFAQSkill
from src.database import initialize_database
from src.dialogue_manager import WELCOME_MESSAGE, new_conversation_state
from src.guardrails.guardrails import (
    medical_advice_response,
    validate_user_message,
)
from src.services.ragservice import RAGService, RAGServiceError

st.set_page_config(
    page_title="Clinic Appointment Assistant",
    page_icon="🏥",
)

initialize_database()


@st.cache_resource
def get_rag_service():
    return RAGService()


appointment_skill = MedicalAppointmentSkill()

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": WELCOME_MESSAGE}
    ]
elif not st.session_state.messages:
    st.session_state.messages.append(
        {"role": "assistant", "content": WELCOME_MESSAGE}
    )
if "conversation" not in st.session_state:
    st.session_state.conversation = new_conversation_state()

st.title("🏥 Clinic Appointment Assistant")
st.caption(
    "Your guide to clinic services, specialists, and appointment requests."
)
st.info(
    "Demo environment: directory details are examples and appointment "
    "requests are simulated; nothing is sent to a clinic. This assistant "
    "does not provide medical advice. Please do not enter personal health "
    "information."
)

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_input = st.chat_input(
    "Ask about clinic services or start an appointment request..."
)
if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    response = validate_user_message(user_input)
    if response is None:
        response = medical_advice_response(user_input)
    if response is None:
        response = appointment_skill.handle(
            user_input,
            st.session_state.conversation,
        )
    if response is None:
        try:
            response = MedicalFAQSkill(get_rag_service()).handle(user_input)
        except RAGServiceError as exc:
            st.error(str(exc))
            response = (
                "The clinic information service is unavailable right now. "
                "No answer was generated; please try again later."
            )
    st.session_state.messages.append({"role": "assistant", "content": response})
    st.rerun()
