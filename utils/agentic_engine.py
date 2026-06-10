"""
agentic_engine.py
-----------------
Agentic layer for Clarix.

This module turns the existing RAG app into an Agentic RAG app by adding:
1. Agent router - decides which tool should be used
2. Tool execution - document QA, quiz, flashcards, calculator, optional web search
3. Final response formatting - shows which tool was used
"""

import ast
import json
import os
import re
import operator
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from groq import Groq

from utils.embedder import retrieve_top_chunks
from utils.qa_engine import generate_answer
from utils.quiz_generator import generate_quiz
from utils.flashcard_generator import generate_flashcards

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL_NAME = "llama-3.3-70b-versatile"


# -----------------------------
# Helper functions
# -----------------------------

def plain_chunks(chunks: List[Any]) -> List[str]:
    """Convert chunk dictionaries into plain text for quiz/flashcard generation."""
    return [c.get("text", "") if isinstance(c, dict) else str(c) for c in chunks]


def extract_json(text: str) -> Dict[str, str]:
    """Safely extract JSON from an LLM response."""
    text = text.strip().replace("```json", "").replace("```", "").strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)

    if match:
        text = match.group(0)

    try:
        return json.loads(text)
    except Exception:
        return {
            "tool": "document_qa",
            "reason": "Router fallback: invalid JSON from LLM."
        }


def call_llm(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.1,
    max_tokens: int = 700
) -> str:
    """Small wrapper for Groq chat completion."""
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )

    return response.choices[0].message.content


# -----------------------------
# Agent router
# -----------------------------

def heuristic_router(question: str) -> Optional[Dict[str, str]]:
    """
    Fast rule-based routing for obvious questions.
    This prevents wrong tool selection for common cases.
    """
    q = question.lower()

    document_words = [
        "document",
        "pdf",
        "uploaded",
        "file",
        "lab sheet",
        "dataset",
        "nicotine dataset",
        "population mean",
        "sample mean",
        "population variance",
        "sample variance",
        "variance from dataset",
        "mean from dataset",
        "from the document",
        "from this document",
        "from the pdf",
        "from this pdf",
        "from this file",
        "according to the document",
        "according to this pdf"
    ]

    quiz_words = [
        "quiz",
        "mcq",
        "multiple choice",
        "test me",
        "questions for me",
        "generate questions",
        "create questions"
    ]

    flashcard_words = [
        "flashcard",
        "flash card",
        "flashcards",
        "flash cards",
        "study card",
        "study cards",
        "cards"
    ]

    web_words = [
        "latest",
        "current",
        "today",
        "recent",
        "news",
        "web",
        "internet",
        "online"
    ]

    # 1. Quiz request
    if any(word in q for word in quiz_words):
        return {
            "tool": "quiz_generator",
            "reason": "The user is asking to generate quiz questions."
        }

    # 2. Flashcard request
    if any(word in q for word in flashcard_words):
        return {
            "tool": "flashcard_generator",
            "reason": "The user is asking to generate flashcards."
        }

    # 3. Document/data request must go to document_qa
    # Important: this must come before calculator.
    if any(word in q for word in document_words):
        return {
            "tool": "document_qa",
            "reason": "The question needs information from the uploaded document or dataset."
        }

    # 4. Web/current information request
    if any(word in q for word in web_words):
        return {
            "tool": "web_search",
            "reason": "The user is asking for current or external information."
        }

    # 5. Direct percentage calculation: 45% of 8500
    if re.search(r"\d+(?:\.\d+)?\s*%\s*of\s*\d+(?:\.\d+)?", q):
        return {
            "tool": "calculator",
            "reason": "The question asks for a direct percentage calculation."
        }

    # 6. Direct symbolic calculation: 120 + 35, 40 / 5
    if re.search(r"\d+\s*(\+|\-|\*|/)\s*\d+", q):
        return {
            "tool": "calculator",
            "reason": "The question contains a direct mathematical expression."
        }

    # 7. Direct word-based calculation: 40 divided by 5
    if re.search(r"\d+\s*(divided by|divide by|times|multiplied by|plus|minus)\s*\d+", q):
        return {
            "tool": "calculator",
            "reason": "The question contains a direct word-based calculation."
        }

    return None


def agent_router(question: str) -> Dict[str, str]:
    """Use rules first, then LLM router for more flexible agentic decisions."""
    quick_decision = heuristic_router(question)

    if quick_decision:
        return quick_decision

    system_prompt = """You are an agent router for a document Q&A application.
Choose exactly one tool for the user's request.

Available tools:
1. document_qa - use for questions about the uploaded PDF/TXT document, summaries, explanations, definitions, key points, comparisons, dataset-based questions, and any calculation that needs values from the document.
2. quiz_generator - use when the user asks to create quiz questions, MCQs, or test questions from the document.
3. flashcard_generator - use when the user asks to create flashcards or study cards from the document.
4. calculator - use only for standalone math calculations where all numbers are directly given in the user question, such as "40 divided by 5", "45% of 8500", or "120 + 35".
5. web_search - use only for latest/current/recent/outside-document questions.

Important routing rules:
- If the question mentions document, PDF, dataset, lab sheet, nicotine dataset, population mean, sample mean, variance from dataset, or uploaded file, select document_qa.
- Do NOT select calculator if the calculation needs data from the uploaded document.
- Select calculator only when the full numeric expression is already available in the user question.
- Select quiz_generator only when the user asks to create quiz questions, MCQs, or test questions.
- Select flashcard_generator only when the user asks to create flashcards or study cards.
- Select web_search only for latest/current/recent/outside-document questions.

Return ONLY valid JSON:
{"tool": "document_qa", "reason": "short reason"}
"""

    user_prompt = f"User question: {question}"
    result = call_llm(system_prompt, user_prompt, temperature=0.0, max_tokens=150)
    decision = extract_json(result)

    allowed_tools = {
        "document_qa",
        "quiz_generator",
        "flashcard_generator",
        "calculator",
        "web_search"
    }

    if decision.get("tool") not in allowed_tools:
        return {
            "tool": "document_qa",
            "reason": "Fallback: unsupported tool selected."
        }

    return decision


# -----------------------------
# Calculator tool
# -----------------------------

_ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _safe_eval(node):
    """Safely evaluate simple arithmetic expressions."""
    if isinstance(node, ast.Num):
        return node.n

    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value

    if isinstance(node, ast.BinOp):
        op_type = type(node.op)

        if op_type not in _ALLOWED_OPERATORS:
            raise ValueError("Unsupported operator")

        return _ALLOWED_OPERATORS[op_type](
            _safe_eval(node.left),
            _safe_eval(node.right)
        )

    if isinstance(node, ast.UnaryOp):
        op_type = type(node.op)

        if op_type not in _ALLOWED_OPERATORS:
            raise ValueError("Unsupported unary operator")

        return _ALLOWED_OPERATORS[op_type](
            _safe_eval(node.operand)
        )

    raise ValueError("Invalid expression")


def calculator_tool(question: str) -> str:
    """Safe calculator for simple arithmetic and percentage questions."""
    q = question.lower()

    # Convert word-based math into symbols
    q = q.replace("divided by", "/")
    q = q.replace("divide by", "/")
    q = q.replace("times", "*")
    q = q.replace("multiplied by", "*")
    q = q.replace("plus", "+")
    q = q.replace("minus", "-")

    # Handle percentage: 45% of 8500
    percent_match = re.search(
        r"(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:\.\d+)?)",
        q
    )

    if percent_match:
        percentage = float(percent_match.group(1))
        value = float(percent_match.group(2))
        return str((percentage / 100) * value)

    # Keep only safe arithmetic characters
    expression = re.sub(r"[^0-9+\-*/(). ]", "", q).strip()

    if not expression:
        return "I could not find a clear calculation expression. Example: 45% of 8500 or 120 + 35."

    try:
        tree = ast.parse(expression, mode="eval")
        return str(_safe_eval(tree.body))
    except Exception:
        return "I could not calculate this safely. Please type the expression like: 120 + 35 or 45% of 8500."


# -----------------------------
# Optional web search tool
# -----------------------------

def web_search_tool(question: str) -> str:
    """
    Optional Tavily web search.
    Works only if tavily-python and TAVILY_API_KEY are available.
    """
    api_key = os.getenv("TAVILY_API_KEY")

    if not api_key:
        return "Web search tool selected, but TAVILY_API_KEY is missing in .env. Add it to enable web search."

    try:
        from tavily import TavilyClient
    except Exception:
        return "Web search tool selected, but tavily-python is not installed. Run: pip install tavily-python"

    client_tavily = TavilyClient(api_key=api_key)

    result = client_tavily.search(
        query=question,
        search_depth="basic",
        max_results=3
    )

    items = result.get("results", [])

    if not items:
        return "No web results found."

    lines = []

    for item in items:
        lines.append(
            f"Title: {item.get('title', '')}\n"
            f"URL: {item.get('url', '')}\n"
            f"Content: {item.get('content', '')}"
        )

    return "\n\n".join(lines)


# -----------------------------
# Tool response formatting
# -----------------------------

def format_quiz(quiz: List[Dict[str, Any]]) -> str:
    """Format quiz JSON into readable text."""
    if not quiz:
        return "I could not generate quiz questions from this document."

    output = ["I generated a quiz from your uploaded document:\n"]

    for i, q in enumerate(quiz, 1):
        output.append(f"Q{i}. {q.get('question', '')}")

        for opt in q.get("options", []):
            output.append(f"   {opt}")

        output.append(f"   Answer: {q.get('answer', '')}\n")

    return "\n".join(output)


def format_flashcards(cards: List[Dict[str, Any]]) -> str:
    """Format flashcard JSON into readable text."""
    if not cards:
        return "I could not generate flashcards from this document."

    output = ["I generated flashcards from your uploaded document:\n"]

    for i, card in enumerate(cards, 1):
        output.append(f"Card {i}")
        output.append(f"Front: {card.get('front', '')}")
        output.append(f"Back: {card.get('back', '')}\n")

    return "\n".join(output)


def synthesize_web_answer(question: str, web_context: str) -> str:
    """Generate final answer from web search context."""
    system_prompt = """You are a helpful assistant. Answer using the provided web search results.
If the web results are insufficient, say that clearly. Keep the answer simple and cite URLs as plain source lines when available."""

    user_prompt = f"""
Question:
{question}

Web results:
{web_context}

Final answer:
"""

    return call_llm(
        system_prompt,
        user_prompt,
        temperature=0.1,
        max_tokens=900
    )


# -----------------------------
# Main Agentic Flow
# -----------------------------

def run_agentic_flow(question: str, index, chunks: List[Any]) -> Dict[str, Any]:
    """Main function called by Streamlit app."""
    decision = agent_router(question)
    tool = decision.get("tool", "document_qa")
    reason = decision.get("reason", "No reason provided.")

    if tool == "document_qa":
        top_chunks = retrieve_top_chunks(question, index, chunks, top_k=5)
        result = generate_answer(question, top_chunks)
        answer = result["answer"]
        sources = result.get("source_chunks", top_chunks)

    elif tool == "quiz_generator":
        num_match = re.search(r"\b(\d{1,2})\b", question)
        num_questions = int(num_match.group(1)) if num_match else 5
        num_questions = max(3, min(num_questions, 10))

        quiz = generate_quiz(
            plain_chunks(chunks),
            num_questions=num_questions
        )

        answer = format_quiz(quiz)
        sources = []

    elif tool == "flashcard_generator":
        num_match = re.search(r"\b(\d{1,2})\b", question)
        num_cards = int(num_match.group(1)) if num_match else 8
        num_cards = max(5, min(num_cards, 20))

        cards = generate_flashcards(
            plain_chunks(chunks),
            num_cards=num_cards
        )

        answer = format_flashcards(cards)
        sources = []

    elif tool == "calculator":
        calc_result = calculator_tool(question)
        answer = f"Calculation result: {calc_result}"
        sources = []

    elif tool == "web_search":
        web_context = web_search_tool(question)

        if "missing" in web_context.lower() or "not installed" in web_context.lower():
            answer = web_context
        else:
            answer = synthesize_web_answer(question, web_context)

        sources = []

    else:
        top_chunks = retrieve_top_chunks(question, index, chunks, top_k=5)
        result = generate_answer(question, top_chunks)
        answer = result["answer"]
        sources = result.get("source_chunks", top_chunks)

    agent_note = f"🧭 Agent selected: {tool}\nReason: {reason}\n\n"

    return {
        "answer": agent_note + answer,
        "tool_used": tool,
        "reason": reason,
        "source_chunks": sources,
    }