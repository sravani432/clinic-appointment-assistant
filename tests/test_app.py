"""Functional tests for dialogue management and PDF RAG behavior."""

import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import Mock

import fitz
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from src import database
from src.agent.skills.medical_appointment_skill import MedicalAppointmentSkill
from src.agent.skills.medical_faq_skill import MedicalFAQSkill
from src.database import create_appointment, get_doctors
from src.dialogue_manager import WELCOME_MESSAGE, new_conversation_state, respond
from src.guardrails.guardrails import medical_advice_response, validate_user_message
from src.services import llmservice, ragservice
from src.services.ragservice import RAGService, RAGServiceError


class DialogueManagerTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.original_db_path = database.DB_PATH
        database.DB_PATH = Path(self.temp_dir.name) / "clinic-test.db"
        database.initialize_database()
        self.state = new_conversation_state()

    def tearDown(self):
        database.DB_PATH = self.original_db_path
        self.temp_dir.cleanup()

    def _start_booking(self, time="10:00 AM"):
        appointment_date = date.today() + timedelta(days=1)
        response = respond(
            f"Book an appointment. My name is Asha, I need Cardiology "
            f"on {appointment_date.isoformat()} at {time}.",
            self.state,
        )
        self.assertIn("Reply YES to confirm", response)
        return appointment_date.isoformat()

    def test_search_doctors_by_specialization(self):
        response = respond("Show me Cardiology doctors", self.state)
        self.assertIn("Dr. Rahul Verma", response)
        self.assertNotIn("Dr. Ananya Sharma", response)

    def test_booking_collects_missing_details_across_turns(self):
        self.assertEqual(
            "May I know your name?",
            respond("Book an appointment", self.state),
        )
        self.assertEqual(
            "Which doctor specialization do you need? Available options: "
            "Dermatology, Cardiology, General Medicine, Pediatrics, Orthopedics.",
            respond("My name is Kavya", self.state),
        )
        self.assertEqual(
            ["Dermatology", "Cardiology", "General Medicine", "Pediatrics", "Orthopedics"],
            self.state["options"],
        )
        self.assertEqual(
            "Which date would you prefer?",
            respond("Cardiology", self.state),
        )
        tomorrow = (date.today() + timedelta(days=1)).isoformat()
        self.assertEqual(
            "Available slots for Dr. Rahul Verma on "
            f"{tomorrow}: 10:00 AM, 11:00 AM, 02:00 PM, 03:30 PM. "
            "Please choose a time.",
            respond("tomorrow", self.state),
        )
        self.assertEqual(
            ["10:00 AM", "11:00 AM", "02:00 PM", "03:30 PM"],
            self.state["options"],
        )
        response = respond("02:00 PM", self.state)
        self.assertIn("Patient: Kavya", response)
        self.assertIn("Specialization: Cardiology", response)
        self.assertEqual([], self.state["options"])

    def test_available_slots_are_shown_for_the_selected_doctor_and_date(self):
        appointment_date = (date.today() + timedelta(days=1)).isoformat()
        doctor_id = get_doctors("Cardiology")[0][0]
        create_appointment(
            "Existing Patient",
            doctor_id,
            appointment_date,
            "10:00 AM",
        )
        respond("Book an appointment", self.state)
        respond("My name is Kavya", self.state)
        respond("Cardiology", self.state)

        response = respond(appointment_date, self.state)

        self.assertIn(f"Available slots for Dr. Rahul Verma on {appointment_date}", response)
        self.assertNotIn("10:00 AM", response)
        self.assertIn("11:00 AM", response)
        self.assertNotIn("10:00 AM", self.state["options"])
        self.assertIn("11:00 AM", self.state["options"])

    def test_booking_recognizes_cardio_as_cardiology(self):
        respond("Book an appointment", self.state)
        respond("My name is Sravani", self.state)

        response = respond("I want a cardio doctor", self.state)

        self.assertIn("Which date would you prefer?", response)
        self.assertEqual("Cardiology", self.state["booking"]["specialization"])

    def test_unlisted_specialization_repeats_prompt_with_available_options(self):
        respond("Book an appointment", self.state)
        respond("My name is Sravani", self.state)

        response = respond("I need a heart surgeon", self.state)

        self.assertIn("Available options: ", response)
        self.assertNotIn("specialization", self.state["booking"])
        self.assertEqual(
            ["Dermatology", "Cardiology", "General Medicine", "Pediatrics", "Orthopedics"],
            self.state["options"],
        )

    def test_confirmation_creates_a_booked_appointment(self):
        appointment_date = self._start_booking()
        response = respond("YES", self.state)
        self.assertIn("confirmed in the demo schedule", response)
        self.assertIn("CLN", response)
        doctor_id = get_doctors("Cardiology")[0][0]
        self.assertNotIn(
            "10:00 AM",
            database.get_available_slots(doctor_id, appointment_date),
        )

    def test_user_can_correct_time_before_confirming(self):
        self._start_booking()
        response = respond("Actually, 11:00 AM please", self.state)
        self.assertIn("Time: 11:00 AM", response)
        self.assertIn(
            "confirmed in the demo schedule",
            respond("confirm", self.state),
        )

    def test_unavailable_slot_offers_alternatives_and_keeps_context(self):
        doctor_id = get_doctors("Cardiology")[0][0]
        appointment_date = (date.today() + timedelta(days=1)).isoformat()
        create_appointment("Synthetic Patient", doctor_id, appointment_date, "10:00 AM")

        response = respond(
            f"Book an appointment. My name is Asha, Cardiology, "
            f"{appointment_date} at 10:00 AM",
            self.state,
        )
        self.assertIn("That slot is unavailable", response)
        self.assertIn("11:00 AM", response)
        response = respond("11:00 AM", self.state)
        self.assertIn("Patient: Asha", response)
        self.assertIn("Time: 11:00 AM", response)

    def test_invalid_calendar_date_is_rejected(self):
        response = respond(
            "Book appointment. My name is Asha, Cardiology, "
            "2026-02-31 at 10:00 AM",
            self.state,
        )
        self.assertIn("valid date", response)
        self.assertNotIn("date", self.state["booking"])

    def test_past_date_is_rejected(self):
        yesterday = (date.today() - timedelta(days=1)).isoformat()
        response = respond(
            f"Book appointment. My name is Asha, Cardiology, "
            f"{yesterday} at 10:00 AM",
            self.state,
        )
        self.assertIn("date is in the past", response)
        self.assertNotIn("date", self.state["booking"])

    def test_invalid_time_is_rejected(self):
        tomorrow = (date.today() + timedelta(days=1)).isoformat()
        response = respond(
            f"Book appointment. My name is Asha, Cardiology, "
            f"{tomorrow} at 12:00 PM",
            self.state,
        )
        self.assertIn("time format or slot is invalid", response)
        self.assertNotIn("time", self.state["booking"])

    def test_cancellation_clears_pending_booking(self):
        respond("Book an appointment", self.state)
        self.assertIn("cancelled", respond("cancel this", self.state))
        self.assertEqual("idle", self.state["booking_status"])
        self.assertEqual({}, self.state["booking"])

    def test_empty_message_gets_recovery_prompt(self):
        self.assertIn("Please enter a message", respond(" ", self.state))

    def test_unmatched_message_returns_welcome_message(self):
        self.assertEqual(WELCOME_MESSAGE, respond("Hello", self.state))

    def test_greeting_is_handled_without_calling_the_faq_service(self):
        llm_service = Mock()
        llm_service.generate.return_value = WELCOME_MESSAGE
        skill = MedicalAppointmentSkill(llm_service)
        self.assertEqual(WELCOME_MESSAGE, skill.handle("hi", self.state))
        llm_service.generate.assert_called_once()
        self.assertIn("hi", llm_service.generate.call_args.args[1])

    def test_appointment_skill_uses_the_workflow_response_as_llm_context(self):
        llm_service = Mock()
        llm_service.generate.return_value = "May I know your name?"
        skill = MedicalAppointmentSkill(llm_service)

        response = skill.handle("Book an appointment", self.state)

        self.assertEqual("May I know your name?", response)
        system_prompt, user_input = llm_service.generate.call_args.args
        self.assertIn("authoritative", system_prompt)
        self.assertIn("Book an appointment", user_input)
        self.assertIn("May I know your name?", user_input)

    def test_appointment_skill_falls_back_to_validated_workflow_on_llm_error(self):
        from src.services.llmservice import LLMServiceError

        llm_service = Mock()
        llm_service.generate.side_effect = LLMServiceError("model unavailable")
        skill = MedicalAppointmentSkill(llm_service)

        response = skill.handle("Book an appointment", self.state)

        self.assertEqual("May I know your name?", response)


class RAGServiceTests(unittest.TestCase):
    def test_chunking_has_configured_overlap(self):
        words = [f"word{i}" for i in range(10)]
        chunks = RAGService.chunk_text(
            " ".join(words), max_words=4, overlap_words=2
        )
        self.assertEqual(
            ["word0 word1 word2 word3", "word2 word3 word4 word5",
             "word4 word5 word6 word7", "word6 word7 word8 word9"],
            chunks,
        )

    def test_chunking_rejects_invalid_overlap(self):
        with self.assertRaises(ValueError):
            RAGService.chunk_text("some words", max_words=3, overlap_words=3)

    def test_pdf_ingestion_preserves_filename_and_page(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            pdf_path = Path(temp_dir) / "clinic-guide.pdf"
            document = fitz.open()
            page = document.new_page()
            page.insert_text((72, 72), "The example clinic opens at 8 AM.")
            document.save(pdf_path)
            document.close()

            service = RAGService.__new__(RAGService)
            service.pdf_dir = Path(temp_dir)
            service.chunk_words = 180
            service.overlap_words = 30
            chunks = service.load_pdf_documents()

        self.assertEqual("clinic-guide.pdf", chunks[0]["metadata"]["source"])
        self.assertEqual(1, chunks[0]["metadata"]["page"])
        self.assertIn("opens at 8 AM", chunks[0]["text"])

    def test_retrieval_uses_chroma_results_and_returns_citations(self):
        service = RAGService.__new__(RAGService)
        service.collection = Mock()
        service.collection.count.return_value = 1
        service.collection.query.return_value = {
            "documents": [["The clinic opens at 8 AM."]],
            "metadatas": [[{"source": "clinic-guide.pdf", "page": 1}]],
            "distances": [[0.12]],
        }
        service.ollama_url = "http://localhost:11434"
        service.ollama_model = "llama3.2:3b"
        service._generate_response = Mock(return_value="It opens at 8 AM [clinic-guide.pdf, page 1].")

        answer = service.answer("When does the clinic open?")
        self.assertIn("clinic-guide.pdf, page 1", answer)
        service.collection.query.assert_called_once()
        service._generate_response.assert_called_once()

    def test_local_llm_request_receives_retrieved_context_and_returns_text(self):
        service = RAGService.__new__(RAGService)
        service.ollama_url = "http://localhost:11434"
        service.ollama_model = "llama3.2:3b"
        response = Mock()
        response.json.return_value = {
            "message": {"content": "The clinic opens at 8 AM [guide.pdf, page 1]."}
        }

        with unittest.mock.patch.object(ragservice.requests, "post", return_value=response) as post:
            answer = service._generate_response(
                "When does the clinic open?",
                [{
                    "text": "Open at 8 AM.",
                    "source": "guide.pdf",
                    "page": 1,
                    "citation": "guide.pdf, page 1",
                }],
            )

        self.assertIn("[guide.pdf, page 1]", answer)
        request = post.call_args.kwargs
        self.assertEqual("http://localhost:11434/api/chat", post.call_args.args[0])
        self.assertIn("Open at 8 AM.", request["json"]["messages"][1]["content"])
        self.assertEqual("llama3.2:3b", request["json"]["model"])

    def test_no_retrieval_does_not_generate_unsupported_answer(self):
        service = RAGService.__new__(RAGService)
        service.collection = Mock()
        service.collection.count.return_value = 0
        service._generate_response = Mock()

        answer = service.answer("What is not in the documents?")
        self.assertIn("couldn't find relevant information", answer)
        service._generate_response.assert_not_called()

    def test_answer_shows_retrieved_excerpts_when_generation_is_unavailable(self):
        service = RAGService.__new__(RAGService)
        service.retrieve = Mock(return_value=[{
            "text": "The example clinic is open from 8 AM to 5 PM.",
            "citation": "medical_faq.json, FAQ 1",
        }])
        service._generate_response = Mock(
            side_effect=RAGServiceError("Could not reach Ollama.")
        )

        answer = service.answer("What are the clinic hours?")

        self.assertIn("answer-generation service is unavailable", answer)
        self.assertIn("open from 8 AM to 5 PM", answer)
        self.assertIn("[medical_faq.json, FAQ 1]", answer)

    def test_source_answer_does_not_require_ollama_generation(self):
        service = RAGService.__new__(RAGService)
        service.retrieve = Mock(return_value=[{
            "text": "The example clinic is open from 8 AM to 5 PM.",
            "citation": "medical_faq.json, FAQ 1",
        }])
        service._generate_response = Mock()

        answer = service.answer_from_sources("What are the clinic hours?")

        self.assertIn("open from 8 AM to 5 PM", answer)
        self.assertIn("[medical_faq.json, FAQ 1]", answer)
        service._generate_response.assert_not_called()

    def test_irrelevant_retrieval_is_filtered_before_llm_generation(self):
        service = RAGService.__new__(RAGService)
        service.collection = Mock()
        service.collection.count.return_value = 1
        service.collection.query.return_value = {
            "documents": [["Unrelated clinic context."]],
            "metadatas": [[{"source": "guide.pdf", "page": 1}]],
            "distances": [[0.91]],
        }
        service._generate_response = Mock()

        answer = service.answer("Explain photosynthesis.")
        self.assertIn("couldn't find relevant information", answer)
        service._generate_response.assert_not_called()

    def test_missing_pdf_directory_is_reported(self):
        service = RAGService.__new__(RAGService)
        service.pdf_dir = Path("missing-clinic-pdf-directory")
        with self.assertRaises(RAGServiceError):
            service.load_pdf_documents()

    def test_curated_json_faq_becomes_citation_ready_documents(self):
        faq_path = (
            Path(__file__).resolve().parents[1]
            / "src"
            / "knowledgebase"
            / "medical_faq.json"
        )
        service = RAGService.__new__(RAGService)
        service.faq_json_path = faq_path
        documents = service.load_faq_documents()
        self.assertTrue(documents)
        self.assertIn("Question:", documents[0]["text"])
        self.assertIn("medical_faq.json, FAQ 1", documents[0]["metadata"]["citation"])
        self.assertIn("answer", documents[0]["metadata"])

    def test_faq_cosine_search_returns_the_best_json_answer(self):
        service = RAGService.__new__(RAGService)
        service.collection = Mock()
        service.faq_json_path = Path("medical_faq.json")
        service.max_retrieval_distance = 0.75
        service.collection.query.return_value = {
            "metadatas": [[{
                "answer": "The example clinic opens at 8 AM.",
                "citation": "medical_faq.json, FAQ 1",
            }]],
            "distances": [[0.18]],
        }

        answer = service.answer_faq("When does the clinic open?")

        self.assertEqual("The example clinic opens at 8 AM.", answer)
        query = service.collection.query.call_args.kwargs
        self.assertEqual({"source": "medical_faq.json"}, query["where"])
        self.assertEqual(1, query["n_results"])

    def test_faq_cosine_search_rejects_a_distant_match(self):
        service = RAGService.__new__(RAGService)
        service.collection = Mock()
        service.faq_json_path = Path("medical_faq.json")
        service.max_retrieval_distance = 0.75
        service.collection.query.return_value = {
            "metadatas": [[{
                "answer": "An unrelated answer.",
                "citation": "medical_faq.json, FAQ 1",
            }]],
            "distances": [[0.91]],
        }

        answer = service.answer_faq("How do I bake bread?")

        self.assertIn("couldn't find a matching clinic FAQ", answer)

    def test_medical_faq_skill_uses_the_faq_search(self):
        rag_service = Mock()
        rag_service.answer_faq.return_value = "Matched FAQ answer."
        llm_service = Mock()
        llm_service.generate.return_value = "Generated FAQ response."

        answer = MedicalFAQSkill(rag_service, llm_service).handle(
            "How do I book?"
        )

        self.assertEqual("Generated FAQ response.", answer)
        rag_service.answer_faq.assert_called_once_with("How do I book?")
        system_prompt, user_input = llm_service.generate.call_args.args
        self.assertIn("only using", system_prompt)
        self.assertIn("How do I book?", user_input)
        self.assertIn("Matched FAQ answer.", user_input)

    def test_medical_faq_does_not_call_llm_without_a_matching_faq(self):
        rag_service = Mock()
        rag_service.answer_faq.return_value = (
            "I couldn't find a matching clinic FAQ. Try asking about clinic hours."
        )
        llm_service = Mock()

        answer = MedicalFAQSkill(rag_service, llm_service).handle(
            "How do I bake bread?"
        )

        self.assertIn("couldn't find a matching clinic FAQ", answer)
        llm_service.generate.assert_not_called()

    def test_medical_faq_returns_matched_answer_when_llm_is_unavailable(self):
        from src.services.llmservice import LLMServiceError

        rag_service = Mock()
        rag_service.answer_faq.return_value = (
            "The clinic is open from 8:00 AM to 5:00 PM."
        )
        llm_service = Mock()
        llm_service.generate.side_effect = LLMServiceError(
            "Could not reach Ollama."
        )

        answer = MedicalFAQSkill(rag_service, llm_service).handle(
            "What are clinic working hours?"
        )

        self.assertEqual(
            "The clinic is open from 8:00 AM to 5:00 PM.",
            answer,
        )


class GuardrailTests(unittest.TestCase):
    def test_empty_and_overlong_user_input_are_rejected(self):
        self.assertIsNotNone(validate_user_message(" "))
        self.assertIsNotNone(validate_user_message("x" * 1001))
        self.assertIsNone(validate_user_message("What are the clinic hours?"))

    def test_medical_advice_request_is_declined(self):
        response = medical_advice_response("Can you diagnose these symptoms?")
        self.assertIn("not diagnosis or treatment", response)
        self.assertIsNone(medical_advice_response("What time does the clinic open?"))


class LLMServiceTests(unittest.TestCase):
    def test_langchain_receives_system_prompt_and_user_input(self):
        observed_messages = []

        def capture_prompt(prompt_value):
            observed_messages.extend(prompt_value.to_messages())
            return AIMessage(content="  Generated response.  ")

        model = RunnableLambda(capture_prompt)
        with unittest.mock.patch.object(
            llmservice, "ChatOllama", return_value=model
        ):
            service = llmservice.LLMService()
            answer = service.generate(
                "You are a clinic assistant.",
                "What are the clinic hours?",
            )

        self.assertEqual("Generated response.", answer)
        self.assertEqual(
            ["You are a clinic assistant.", "What are the clinic hours?"],
            [message.content for message in observed_messages],
        )


if __name__ == "__main__":
    unittest.main()

