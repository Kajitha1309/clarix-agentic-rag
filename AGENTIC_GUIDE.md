# Clarix Agentic RAG Upgrade Guide

## What changed
Your original app was a normal RAG system:

User question -> retrieve document chunks -> Groq generates answer

Now it has an agentic layer:

User question -> agent router -> selected tool -> tool result -> final answer

## New agent tools

1. `document_qa`
   - Answers normal questions from the uploaded document.
   - Uses your existing `retrieve_top_chunks()` and `generate_answer()`.

2. `quiz_generator`
   - Runs when the user asks for quiz, MCQ, or test questions.
   - Uses your existing `generate_quiz()`.

3. `flashcard_generator`
   - Runs when the user asks for flashcards/study cards.
   - Uses your existing `generate_flashcards()`.

4. `calculator`
   - Runs for simple math and percentage questions.

5. `web_search`
   - Runs for latest/current/recent/outside-document questions.
   - Optional. Requires `TAVILY_API_KEY` and `tavily-python`.

## Files added

- `utils/agentic_engine.py`
- `.env.example`
- `AGENTIC_GUIDE.md`

## Files modified

- `app.py`
  - Added `run_agentic_flow()` import.
  - Replaced direct RAG answering with agentic flow.

- `requirements.txt`
  - Added `chromadb` because your embedder uses ChromaDB.
  - Added `tavily-python` for optional web search.

## Run steps

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Then edit `.env`:

```env
GROQ_API_KEY=your_groq_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here
```

Tavily is optional. If you do not want web search, keep only Groq.

Run:

```bash
streamlit run app.py
```

## Test questions

### Document QA
```text
Summarize this document
What are the key topics?
Explain the main concept
```

### Quiz tool
```text
Generate 5 MCQ questions from this document
Create a quiz for me
```

### Flashcard tool
```text
Create 8 flashcards from this document
Make study cards for this PDF
```

### Calculator tool
```text
Calculate 45% of 8500
120 + 35 * 2
```

### Web search tool
```text
What is the latest version of LangChain?
Search online for recent RAG trends
```

## How to explain this in your project/demo

This project upgrades Clarix from a normal RAG chatbot into an Agentic RAG assistant. The agent first analyzes the user's query and selects the most suitable tool. If the user asks a document-based question, it uses the document retriever and answer generator. If the user asks for learning support, it activates quiz or flashcard generation. If the question requires calculation, it uses a calculator tool. If the question asks for latest external information, it can use a web search tool. This makes the system more flexible than a basic RAG pipeline because it can decide actions instead of always doing the same retrieval step.
