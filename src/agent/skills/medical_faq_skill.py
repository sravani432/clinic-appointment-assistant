"""Skill for retrieved clinic FAQ responses."""

from src.services.llmservice import LLMService


class MedicalFAQSkill:
    """Answer clinic questions using retrieved FAQ content and an LLM."""

    SYSTEM_PROMPT = (
        "You are a clinic information assistant. Answer the user's question "
        "only using the retrieved FAQ answer supplied in their message. "
        "Do not add unsupported clinic facts, medical advice, or citation "
        "labels. If the FAQ content does not answer the question, say that "
        "the information is not available in the FAQ and suggest contacting "
        "the clinic. Keep the response concise."
    )

    def __init__(self, rag_service, llm_service=None):
        self.rag_service = rag_service
        self.llm_service = (
            llm_service if llm_service is not None else LLMService()
        )

    def handle(self, question):
        faq_answer = self.rag_service.answer_faq(question)
        if faq_answer.startswith("I couldn't find a matching clinic FAQ."):
            return faq_answer

        user_input = (
            f"User question: {question}\n\n"
            f"Retrieved FAQ answer:\n{faq_answer}"
        )
        return self.llm_service.generate(self.SYSTEM_PROMPT, user_input)
