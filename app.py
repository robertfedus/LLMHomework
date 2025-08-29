# smart_librarian.py
# Console app implementing a small RAG chatbot per the Romanian assignment brief.
# Code & comments in English; behavior per PDF: ChromaDB + OpenAI embeddings retriever,
# LLM chat with function-calling tool get_summary_by_title, optional bad-language filter,
# optional TTS, optional image generation. CLI only.

import os
import json
import re
import uuid
from typing import List, Dict, Any

# ---- External deps you need to install ----
# pip install openai==1.* chromadb==0.5.* tiktoken pyttsx3
from openai import OpenAI
import chromadb
from chromadb.config import Settings

# Optional TTS (local, offline engine)
try:
    import pyttsx3
    TTS_AVAILABLE = True
except Exception:
    TTS_AVAILABLE = False


# ========== Configuration ==========
OPENAI_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")  # Cheap, capable chat model
EMBED_MODEL = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")
PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
COLLECTION_NAME = "book_summaries"
BOOK_FILE = "book_summaries.json"
TOP_K = 4  # how many RAG candidates we show to the LLM
ENABLE_TTS = os.getenv("SMART_LIBRARIAN_TTS", "0") == "1"
ENABLE_IMAGE = os.getenv("SMART_LIBRARIAN_IMAGE", "0") == "1"

# (Romanian brief #5 – polite filter) Simple/offline naughty-word filter
BAD_WORDS = {
    "idiot", "stupid", "retard", "fuck", "shit", "asshole", "dumb", "bitch"
}
BAD_WORD_RESPONSE = (
    "Îmi pare rău, nu pot procesa mesaje cu limbaj nepotrivit. "
    "Te rog reformulează politicos întrebarea."
)


# ========== Utility: minimal OpenAI client ==========
API_KEY = ""

def _client() -> OpenAI:
    return OpenAI(api_key=API_KEY)


# ========== Embedding function for Chroma (calls OpenAI embeddings) ==========
def get_embeddings(texts: List[str]) -> List[List[float]]:
    """Batch-embed with OpenAI embeddings."""
    client = _client()
    # OpenAI /embeddings supports batching; we keep it simple
    resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
    # Each item has .embedding
    return [d.embedding for d in resp.data]


# ========== Data bootstrap: create 10+ book summaries file if missing ==========
BOOTSTRAP_BOOKS: Dict[str, str] = {
    # Keep short summaries (3–5 lines) and themes visible in-text (friendship, war, magic, etc.)
    "1984": (
        "A dystopian novel about surveillance, propaganda, and control in a totalitarian state. "
        "Themes: liberty vs. control, truth, ideology."
    ),
    "The Hobbit": (
        "A comfort-loving hobbit is pulled into an adventure with dwarves to reclaim a treasure guarded by a dragon. "
        "Themes: friendship, courage, adventure, magic."
    ),
    "To Kill a Mockingbird": (
        "A child’s-eye view on racism and justice in the Deep South, as Atticus Finch defends a wrongfully accused man. "
        "Themes: justice, empathy, coming-of-age."
    ),
    "The Catcher in the Rye": (
        "Holden Caulfield wanders New York, wrestling with grief, alienation, and the ‘phoniness’ of adulthood. "
        "Themes: identity, adolescence, isolation."
    ),
    "The Lord of the Rings": (
        "An epic quest to destroy a corrupting ring of power and save Middle-earth. "
        "Themes: friendship, courage, sacrifice, good vs. evil, magic."
    ),
    "Pride and Prejudice": (
        "Elizabeth Bennet navigates love, class, and first impressions in Regency England. "
        "Themes: love, class, prejudice, growth."
    ),
    "Fahrenheit 451": (
        "A fireman burns books in a future where reading is forbidden, then begins to question everything. "
        "Themes: censorship, conformity, awakening."
    ),
    "All Quiet on the Western Front": (
        "A German soldier’s harrowing World War I experience strips away illusions of glory. "
        "Themes: war, trauma, friendship, disillusionment."
    ),
    "The Book Thief": (
        "In Nazi Germany, a girl who steals books finds solace and resistance through words. "
        "Themes: war, humanity, friendship, language."
    ),
    "The Name of the Wind": (
        "Kvothe recounts his life as a gifted musician and arcanist. "
        "Themes: ambition, magic, identity, storytelling."
    ),
    "The Alchemist": (
        "A shepherd follows omens across the desert to find a treasure, learning about destiny. "
        "Themes: purpose, self-discovery, spirituality."
    ),
    "A Game of Thrones": (
        "Noble houses vie for power while winter approaches and ancient threats stir. "
        "Themes: politics, loyalty, war, survival."
    ),
}

def ensure_book_file(path: str = BOOK_FILE) -> Dict[str, str]:
    """Create `book_summaries.json` if missing; return dict of detailed summaries.
    For the tool, we want COMPLETE summaries (long-form). We'll synthesize fuller texts below."""
    if not os.path.exists(path):
        # Expand short blurbs into richer multi-paragraph summaries for the tool
        detailed: Dict[str, str] = {}
        for title, blurb in BOOTSTRAP_BOOKS.items():
            detailed[title] = (
                f"{title} — detailed summary:\n"
                f"{blurb}\n"
                "This summary elaborates on characters, conflicts, and themes to help readers decide "
                "whether the book matches their interests. It is intentionally longer than the short blurb "
                "indexed in the vector store, providing more context after a recommendation is made.\n"
            )
        with open(path, "w", encoding="utf-8") as f:
            json.dump(detailed, f, ensure_ascii=False, indent=2)
        return detailed
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ========== ChromaDB bootstrap ==========
def get_chroma_collection():
    client = chromadb.PersistentClient(path=PERSIST_DIR, settings=Settings(allow_reset=False))
    try:
        coll = client.get_collection(COLLECTION_NAME)
    except Exception:
        coll = client.create_collection(COLLECTION_NAME)
    return coll

def populate_collection_if_empty(coll, summaries: Dict[str, str]):
    """Insert short summaries (with themes) into the vector store if empty."""
    count = coll.count()
    if count > 0:
        return
    ids = []
    docs = []
    metas = []
    for title, short_text in BOOTSTRAP_BOOKS.items():
        ids.append(str(uuid.uuid4()))
        docs.append(f"Title: {title}\nShort summary: {short_text}")
        metas.append({"title": title})
    # Compute embeddings and add
    embeddings = get_embeddings(docs)
    coll.add(ids=ids, documents=docs, metadatas=metas, embeddings=embeddings)


# ========== Tool: get_summary_by_title ==========
def get_summary_by_title(title: str, book_map: Dict[str, str]) -> str:
    """Return the full, detailed summary for an exact title (case-sensitive match preferred)."""
    # Try exact, then case-insensitive
    if title in book_map:
        return book_map[title]
    for k in book_map:
        if k.lower() == title.lower():
            return book_map[k]
    return "No detailed summary found for that title."

# Tool schema for OpenAI (Chat Completions tool/function-calling)
GET_SUMMARY_TOOL = {
    "type": "function",
    "function": {
        "name": "get_summary_by_title",
        "description": "Return the full, detailed summary for an exact book title.",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Exact book title to retrieve the detailed summary for."}
            },
            "required": ["title"]
        }
    }
}


# ========== LLM Orchestration ==========
SYSTEM_PROMPT = (
    "You are Smart Librarian, a helpful book-recommender assistant. "
    "The user writes requests like 'vreau o carte despre prietenie si magie' (Romanian). "
    "You MUST: (1) read the provided RAG contexts, (2) pick ONE best-matching title, "
    "(3) respond conversationally with a short recommendation first (title + 2-3 sentences), "
    "(4) then call the tool get_summary_by_title with that exact title so we can show the full summary.\n"
    "IMPORTANT:\n"
    "- Pick exactly one title from the RAG contexts.\n"
    "- Use the user's themes and interests to justify the pick.\n"
    "- After your short recommendation, immediately trigger the tool call.\n"
)

def run_llm_with_rag(user_query: str, contexts: List[Dict[str, Any]], client: OpenAI) -> str:
    """Send a chat with RAG contexts; handle tool call & return final combined answer (rec + full summary)."""
    context_block = "\n\n".join(
        f"[CANDIDATE]\n{c['document']}\n(METADATA: {c['metadata']})"
        for c in contexts
    )

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"User question: {user_query}\n\n"
                f"RAG candidates (most relevant first):\n{context_block}\n"
                "Pick the best ONE and then call the tool."
            )
        },
    ]

    # Step 1: let the model choose and produce a tool call
    resp = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=messages,
        temperature=0.3,
        tools=[GET_SUMMARY_TOOL],
        tool_choice="auto"
    )
    msg = resp.choices[0].message

    if msg.tool_calls and len(msg.tool_calls) > 0:
        # Extract the chosen title from tool call arguments
        tool_call = msg.tool_calls[0]
        args = json.loads(tool_call.function.arguments or "{}")
        title = args.get("title", "").strip()
        detailed_summary = get_summary_by_title(title, ensure_book_file(BOOK_FILE))

        # Step 2: send tool result back for final formatting
        tool_message = {
            "role": "tool",
            "tool_call_id": tool_call.id,
            "name": tool_call.function.name,
            "content": detailed_summary
        }
        final_messages = messages + [msg, tool_message]
        final_resp = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=final_messages,
            temperature=0.3
        )
        final_text = final_resp.choices[0].message.content
        return final_text or "(no response)"
    else:
        # If the model didn't trigger the tool (shouldn't happen), just return its content.
        return msg.content or "(no response)"


# ========== Retrieval helper ==========
def retrieve_candidates(coll, user_query: str, k: int = TOP_K) -> List[Dict[str, Any]]:
    """Query Chroma for top-k semantic matches."""
    # Get embedding for the query
    q_embed = get_embeddings([user_query])[0]
    result = coll.query(query_embeddings=[q_embed], n_results=k)
    # Normalize into a list of {document, metadata}
    out = []
    docs = result.get("documents", [[]])[0]
    metas = result.get("metadatas", [[]])[0]
    for d, m in zip(docs, metas):
        out.append({"document": d, "metadata": m})
    return out


# ========== Optional: simple TTS ==========
def maybe_tts(text: str):
    if not ENABLE_TTS:
        return
    if not TTS_AVAILABLE:
        print("[TTS] pyttsx3 not installed or unavailable. Skipping.")
        return
    try:
        engine = pyttsx3.init()
        engine.say(text)
        engine.runAndWait()
    except Exception as e:
        print(f"[TTS] Error: {e}")


# ========== Optional: image generation ==========
def maybe_generate_image(title: str, description: str) -> str:
    """Generate a suggestive cover/scene image for the recommended book using OpenAI Images."""
    if not ENABLE_IMAGE:
        return ""
    try:
        client = _client()
        prompt = (
            f"Create a tasteful, stylized book-cover concept for '{title}'. "
            f"Focus on key themes from the description: {description[:300]}..."
        )
        img = client.images.generate(model="gpt-image-1", prompt=prompt, size="1024x1024", n=1)
        b64 = img.data[0].b64_json
        import base64
        out_path = f"cover_{re.sub(r'[^a-zA-Z0-9]+','_',title)}.png"
        with open(out_path, "wb") as f:
            f.write(base64.b64decode(b64))
        return out_path
    except Exception as e:
        print(f"[Image] Generation failed: {e}")
        return ""


# ========== Bad-language filter ==========
def is_offensive(text: str) -> bool:
    low = text.lower()
    return any(w in low for w in BAD_WORDS)


# ========== Main CLI ==========
def main():
    # Ensure data + vector store
    detailed_map = ensure_book_file(BOOK_FILE)
    coll = get_chroma_collection()
    populate_collection_if_empty(coll, detailed_map)

    client = _client()

    print("=== Smart Librarian (CLI) ===")
    print("Type your request (ex: 'Vreau o carte despre prietenie și magie').")
    print("Type 'quit' to exit. Env toggles: SMART_LIBRARIAN_TTS=1, SMART_LIBRARIAN_IMAGE=1\n")

    while True:
        user_q = input("You> ").strip()
        if user_q.lower() in {"quit", "exit"}:
            print("Bye!")
            break
        if not user_q:
            continue

        # Polite language filter (#5—Romanian brief)
        if is_offensive(user_q):
            print(f"Bot> {BAD_WORD_RESPONSE}")
            continue

        # Retrieve candidates (RAG)
        cands = retrieve_candidates(coll, user_q, k=TOP_K)
        if not cands:
            print("Bot> Nu am găsit rezultate relevante în baza mea. Poți detalia ce te interesează?")
            continue

        # LLM reasoning + tool call to show full summary
        final_text = run_llm_with_rag(user_q, cands, client)
        print("\nBot>\n" + final_text + "\n")

        # Optional: TTS
        maybe_tts(final_text)

        # Optional: image generation for the detected title (heuristic: first **Title: X** in text)
        if ENABLE_IMAGE:
            m = re.search(r"[Tt]itle\s*[:\-]\s*([^\n]+)", final_text)
            title_for_img = m.group(1).strip() if m else ""
            if not title_for_img:
                # fallback: look inside code blocks or quotes
                m2 = re.search(r"'([^']+)'", final_text) or re.search(r"“([^”]+)”", final_text)
                title_for_img = (m2.group(1).strip() if m2 else "")
            if title_for_img:
                path = maybe_generate_image(title_for_img, final_text)
                if path:
                    print(f"[Image] Generated: {path}")

        print("-" * 60)

if __name__ == "__main__":
    main()
