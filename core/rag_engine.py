"""
Module 18: RAG Explanation Engine

Turns a category's raw prediction (already computed by predictor.py /
explainability.py) into a natural-language explanation, grounded in
two markdown knowledge files instead of the LLM's own training data:

    README.md                 - Policy Layer ("### CATEGORY: <NAME>")
    PERFORMANCE_GUIDELINES.md  - Evidence Layer ("### PERFORMANCE: <NAME>")

Design notes (so this is defensible in a viva/interview, not just code
that runs):

1. Chunking is plain Python regex splitting on "### " headers, NOT
   LangChain's MarkdownHeaderTextSplitter. For two files with a known,
   simple, consistent header pattern, a 10-line regex function is
   easier to test and explain than pulling in a library whose splitting
   rules I'd otherwise have to read source code to fully trust. If the
   knowledge base grows to many files with nested headers, switching to
   a library splitter would be the right call - it isn't needed yet.

2. The "join" between the two files (matching CATEGORY: THREAT in
   README.md to PERFORMANCE: THREAT in PERFORMANCE_GUIDELINES.md) is
   NOT something any splitter does automatically - it's a plain
   dictionary lookup by normalized category name, written here as
   retrieve_category_context(). Worth being able to say this precisely:
   the splitter only produces clean chunks, the join logic is mine.

3. Retrieval here is exact-match-by-category-name, not vector/embedding
   similarity search. This is a deliberate choice, not a missing
   feature: the predictor already tells us exactly which category
   fired (e.g. "threat"), so there is no ambiguous query to embed and
   search for - we already know the exact section we need. Embedding-
   based retrieval would add cost and complexity without adding
   accuracy for this specific use case.

4. Grounding, not generation-from-scratch: the LLM is given the
   retrieved policy + evidence chunks and instructed to use ONLY that
   content. This reduces hallucination risk but does not eliminate it
   (an LLM can still paraphrase loosely) - see the prompt constraints
   below for how this is mitigated.

5. Generation backend: Ollama, running locally on localhost:11434,
   not a paid cloud API. This is a deliberate cost/privacy choice for
   a college project, not a workaround - no API key, no per-call
   billing, no comment text leaves the machine. The retrieval logic
   above (chunking + the category join) is completely independent of
   which model generates the final text: swapping back to a hosted
   API later would only require changing _call_llm() below, nothing
   in load_knowledge_base() or retrieve_category_context().

Usage:
    from core.rag_engine import explain_category

    explanation = explain_category(
        category="threat",
        comment_text="naan unna kollividuven",
    )
    print(explanation)

Requires Ollama running locally with a model pulled, e.g.:
    ollama pull llama3.2
(Ollama starts its own background service after install - no need to
run "ollama serve" manually on Windows.)
"""

import os
import re
import requests

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
README_PATH = os.path.join(BASE_DIR, "README.md")
PERFORMANCE_PATH = os.path.join(BASE_DIR, "PERFORMANCE_GUIDELINES.md")

# Category names as they appear in the headers, normalized to match
# the keys predictor.py already uses (CATEGORIES in predictor.py:
# insult, threat, hate_speech, body_shaming, harassment).
CATEGORY_HEADER_MAP = {
    "insult": "INSULT",
    "threat": "THREAT",
    "hate_speech": "HATE_SPEECH",
    "body_shaming": "BODY_SHAMING",
    "harassment": "HARASSMENT",
}


# ── Step 1: Chunking ───────────────────────────────────────────
def chunk_by_header(markdown_text: str, header_prefix: str) -> dict:
    """Split a markdown file into {header_name: chunk_body} using
    plain regex on '### <header_prefix>: <NAME>' headers.

    Example: header_prefix="CATEGORY" matches "### CATEGORY: THREAT"
    and returns {"THREAT": "<everything until the next ### or end>"}.

    Sections are delimited by the next '### ' heading or end of file,
    matching the '---' + '### ' pattern both knowledge files use.
    """
    pattern = re.compile(
        rf"###\s*{header_prefix}:\s*([A-Z_]+)\s*\n(.*?)(?=\n###\s|\Z)",
        re.DOTALL,
    )
    chunks = {}
    for match in pattern.finditer(markdown_text):
        name = match.group(1).strip()
        body = match.group(2).strip()
        chunks[name] = body
    return chunks


def load_knowledge_base() -> dict:
    """Reads both markdown files and returns the two chunk dicts.
    Raises FileNotFoundError early (not a silent empty dict) so a
    missing knowledge file fails loudly at startup, not with a vague
    'no context found' message deep in a Streamlit callback."""
    if not os.path.exists(README_PATH):
        raise FileNotFoundError(f"Policy layer missing: {README_PATH}")
    if not os.path.exists(PERFORMANCE_PATH):
        raise FileNotFoundError(f"Evidence layer missing: {PERFORMANCE_PATH}")

    with open(README_PATH, "r", encoding="utf-8") as f:
        readme_text = f.read()
    with open(PERFORMANCE_PATH, "r", encoding="utf-8") as f:
        performance_text = f.read()

    policy_chunks = chunk_by_header(readme_text, "CATEGORY")
    evidence_chunks = chunk_by_header(performance_text, "PERFORMANCE")
    return {"policy": policy_chunks, "evidence": evidence_chunks}


# ── Step 2: Retrieval Orchestrator (the "join") ────────────────
def retrieve_category_context(category: str, knowledge_base: dict = None) -> dict:
    """The dual-retrieve step: given a predictor category key (e.g.
    "hate_speech"), fetch the matching policy chunk from README.md and
    the matching evidence chunk from PERFORMANCE_GUIDELINES.md.

    This is the manual "join" - a dictionary lookup by normalized
    category name, not anything a markdown splitter does on its own.

    Returns {"policy": str|None, "evidence": str|None, "found": bool}.
    Missing chunks return None rather than raising, so a caller can
    decide how to degrade (e.g. skip RAG, fall back to raw category
    name) instead of the whole explanation pipeline crashing on one
    missing section.
    """
    if knowledge_base is None:
        knowledge_base = load_knowledge_base()

    header_name = CATEGORY_HEADER_MAP.get(category)
    if header_name is None:
        return {"policy": None, "evidence": None, "found": False}

    policy = knowledge_base["policy"].get(header_name)
    evidence = knowledge_base["evidence"].get(header_name)

    return {
        "policy": policy,
        "evidence": evidence,
        "found": policy is not None and evidence is not None,
    }


# ── Step 3: Prompt assembly + generation ───────────────────────
SYSTEM_PROMPT = (
    "You are an explanation assistant for CyberShield, a Tanglish "
    "cyberbullying detection system. You must explain a classification "
    "decision using ONLY the Policy Definition and Performance Evidence "
    "provided below - do not introduce any rule, statistic, or claim "
    "that is not present in this context.\n\n"
    "CRITICAL - numbers: Quote every number (precision, recall, F1, "
    "training example counts, percentages) EXACTLY as written in the "
    "Performance Evidence. Do NOT recompute, round differently, or "
    "restate a percentage in a different form - copy the figures "
    "verbatim. If you are not fully sure of a number, omit it rather "
    "than guess.\n\n"
    "CRITICAL - what 'Reliable' means: 'Reliable: True' means this "
    "category has enough labeled examples to trust the precision/recall "
    "numbers themselves - it does NOT mean the model catches every "
    "real case. A reliable category can still have low recall (i.e. "
    "it misses real cases) - state both facts together, not as a "
    "contradiction, e.g. 'this category's metrics are trustworthy, "
    "and those metrics show it still misses some real cases.'\n\n"
    "If the Performance Evidence states 'Reliable: False', you MUST "
    "explicitly tell the user this category's prediction is not yet "
    "trustworthy and explain why (e.g. too few training examples) - "
    "never omit this caveat.\n\n"
    "Be professional, concise (3-5 sentences), and constructive rather "
    "than accusatory toward the comment's author."
)


def build_prompt(category: str, comment_text: str, context: dict) -> list:
    """Builds the chat messages list passed to the LLM. Kept as its
    own function (not inlined into explain_category) so the exact
    prompt can be unit-tested or printed for a report/viva without
    making a real API call."""
    user_content = (
        f"Comment being explained: \"{comment_text}\"\n"
        f"Detected category: {category}\n\n"
        f"--- POLICY DEFINITION (from README.md) ---\n"
        f"{context['policy']}\n\n"
        f"--- PERFORMANCE EVIDENCE (from PERFORMANCE_GUIDELINES.md) ---\n"
        f"{context['evidence']}\n\n"
        f"Using ONLY the above, explain to the comment's author why this "
        f"was flagged, and how much the system's confidence in this "
        f"specific category should be trusted."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


OLLAMA_URL = "http://localhost:11434/api/chat"
DEFAULT_MODEL = "llama3.2"


def _call_llm(messages: list, model: str = DEFAULT_MODEL) -> str:
    """Sends the chat messages to a locally-running Ollama server and
    returns the generated text. Kept as its own function (separate
    from explain_category) so the generation backend can be swapped
    later - e.g. back to a hosted API - by changing only this one
    function, not the retrieval/chunking logic above it.

    Raises a clear, specific error if Ollama isn't reachable (not
    installed, not running, or the model wasn't pulled yet), instead
    of letting a raw ConnectionError surface - explain_category()
    catches this and shows a graceful fallback in the UI.
    """
    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": model,
                "messages": messages,
                "stream": False,
                "options": {"temperature": 0.3},
            },
            timeout=60,
        )
    except requests.exceptions.ConnectionError:
        raise RuntimeError(
            "Could not reach Ollama at localhost:11434. Is Ollama "
            "installed and running? (It should start automatically "
            "after install - try opening a new terminal and running "
            "'ollama list' to check.)"
        )

    if response.status_code == 404:
        raise RuntimeError(
            f"Model '{model}' not found in Ollama. Pull it first with: "
            f"ollama pull {model}"
        )
    response.raise_for_status()

    data = response.json()
    return data["message"]["content"].strip()


def explain_category(
    category: str,
    comment_text: str,
    model: str = DEFAULT_MODEL,
    knowledge_base: dict = None,
) -> str:
    """Full pipeline: retrieve -> assemble prompt -> generate.

    Returns a plain string explanation. If the knowledge base has no
    matching chunks for this category (CATEGORY_HEADER_MAP miss, or a
    chunk genuinely missing from the markdown files), returns a clear
    fallback string instead of calling the LLM with empty context -
    grounding only works if there is actually something to ground on.
    """
    context = retrieve_category_context(category, knowledge_base)

    if not context["found"]:
        return (
            f"No policy/evidence documentation found for category "
            f"'{category}'. Cannot generate a grounded explanation."
        )

    messages = build_prompt(category, comment_text, context)
    return _call_llm(messages, model=model)


if __name__ == "__main__":
    # Quick manual check - does NOT require a live API key to test
    # the retrieval half independently of generation.
    kb = load_knowledge_base()
    print("Policy chunks found:", list(kb["policy"].keys()))
    print("Evidence chunks found:", list(kb["evidence"].keys()))
    print()

    test_context = retrieve_category_context("harassment", kb)
    print("Retrieved for 'harassment':")
    print("  found:", test_context["found"])
    print("  policy snippet:", (test_context["policy"] or "")[:120], "...")
    print("  evidence snippet:", (test_context["evidence"] or "")[:120], "...")

    # Uncomment to test full generation (requires Ollama running
    # locally with the model already pulled, e.g. "ollama pull llama3.2"):
    # explanation = explain_category("harassment", "expose panniduven nu mokka pesura")
    # print("\nGenerated explanation:\n", explanation)
