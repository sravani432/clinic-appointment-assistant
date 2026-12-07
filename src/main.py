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


def clinic_information_answer(question):
    try:
        return MedicalFAQSkill(get_rag_service()).handle(question)
    except RAGServiceError as exc:
        st.error(str(exc))
        return (
            "The clinic information service is unavailable right now. "
            "No answer was generated; please try again later."
        )


appointment_skill = MedicalAppointmentSkill()
GENERAL_CLINIC_INFO_QUERY = (
    "Please summarize the clinic's services, listed specialties, opening "
    "hours, location, contact details, and appointment options."
)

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

if st.session_state.conversation["booking_status"] == "idle":
    booking_column, information_column = st.columns(2)
    with booking_column:
        start_booking = st.button(
            "1. Book an appointment",
            use_container_width=True,
        )
    with information_column:
        show_clinic_information = st.button(
            "2. clinic information",
            use_container_width=True,
        )

    if start_booking:
        st.session_state.messages.append({
            "role": "user",
            "content": "1. Book an appointment",
        })
        response = appointment_skill.handle(
            "Book an appointment",
            st.session_state.conversation,
        )
        st.session_state.messages.append({"role": "assistant", "content": response})
        st.rerun()

    if show_clinic_information:
        st.session_state.messages.append({
            "role": "user",
            "content": "2. clinic information",
        })
        response = clinic_information_answer(GENERAL_CLINIC_INFO_QUERY)
        st.session_state.messages.append({"role": "assistant", "content": response})
        st.rerun()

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
        response = clinic_information_answer(user_input)
    st.session_state.messages.append({"role": "assistant", "content": response})
    st.rerun()
