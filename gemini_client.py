from google import genai

_MODEL_NAME = "gemini-flash-latest"


def get_client(api_key):
    return genai.Client(api_key=api_key)


def _build_prompt(question, retrieved_chunks, chat_history=None):
    context_text = "\n\n---\n\n".join(
        f"[Source: {chunk['source']}]\n{chunk['text']}" for chunk in retrieved_chunks
    )

    history_text = ""
    if chat_history:
        for turn in chat_history[-6:]:  # keep last few turns for context
            role = "User" if turn["role"] == "user" else "Assistant"
            history_text += f"{role}: {turn['content']}\n"

    return f"""You are a helpful assistant answering questions based ONLY on the provided document excerpts.
If the answer isn't in the excerpts, say you don't know based on the uploaded documents — don't make things up.
Cite which source file supports your answer when relevant.

Conversation so far:
{history_text}

Document excerpts:
{context_text}

Question: {question}

Answer:"""


def generate_answer(client, question, retrieved_chunks, chat_history=None):
    """
    Builds a RAG prompt from retrieved chunks and asks Gemini to answer,
    grounded only in that context. Returns the full answer at once.
    """
    prompt = _build_prompt(question, retrieved_chunks, chat_history)
    response = client.models.generate_content(
        model=_MODEL_NAME,
        contents=prompt,
    )
    return response.text


def generate_answer_stream(client, question, retrieved_chunks, chat_history=None):
    """
    Same as generate_answer, but yields the response piece by piece as it's
    generated, so the UI can display it word-by-word instead of all at once.
    """
    prompt = _build_prompt(question, retrieved_chunks, chat_history)
    for chunk in client.models.generate_content_stream(
        model=_MODEL_NAME,
        contents=prompt,
    ):
        if chunk.text:
            yield chunk.text
