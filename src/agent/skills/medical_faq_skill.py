"""Skill for citation-grounded clinic FAQ responses."""


class MedicalFAQSkill:
    """Delegate clinic information questions to the RAG service."""

    def __init__(self, rag_service):
        self.rag_service = rag_service

    def handle(self, question):
        return self.rag_service.answer_faq(question)
