"""LangChain-backed Ollama response generation."""

import os

import httpx
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from ollama import ResponseError


class LLMServiceError(RuntimeError):
    """Raised when the configured chat model cannot generate a response."""


class LLMService:
    """Generate a response from a system prompt and user-provided input."""

    def __init__(self, base_url=None, model=None):
        self.model = ChatOllama(
            base_url=(base_url or os.getenv(
                "OLLAMA_BASE_URL", "http://localhost:11434"
            )).rstrip("/"),
            model=model or os.getenv("OLLAMA_MODEL", "llama3.2:3b"),
            temperature=0,
        )

    def generate(self, system_prompt, user_input):
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{user_input}"),
        ])
        chain = prompt | self.model
        try:
            response = chain.invoke({"user_input": user_input})
        except (httpx.HTTPError, ResponseError) as exc:
            raise LLMServiceError(
                "Could not reach the configured Ollama model. Check that "
                "Ollama is running and the configured model is available."
            ) from exc

        content = response.content
        if not isinstance(content, str) or not content.strip():
            raise LLMServiceError("The configured model returned an empty response.")
        return content.strip()
