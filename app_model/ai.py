
"""
ai.py - Week 12: ask an AI model questions about your own data.

Uses Google's Gemini API through the google-genai library.
"""

from google import genai
from google.genai import errors

# ---- Settings ------------------------------------------------------------------
AI_PROVIDER = "gemini"
AI_SETTINGS = {
    "gemini": {"model": "gemini-3.5-flash-lite"},
}
# Model names change over time. If you get a "model not found" error, look at the
# provider's current model list and paste a current name into "model" above.

SYSTEM_PROMPT = (
    "You are a careful data assistant inside a small app. You are given a summary "
    "of the app's dataset. Answer using only that summary. If the summary does not "
    "contain the answer, say so instead of guessing. Keep answers short."
)


def build_data_summary(df, sample_rows=5):
    """Turn a DataFrame into a short piece of text the AI can read.

    We send a SUMMARY, not the whole table: it is cheaper and faster,
    and it keeps the rest of your data private.
    """
    lines = [f"The dataset has {len(df)} rows and these columns: {', '.join(df.columns)}."]

    numbers = df.select_dtypes("number").drop(columns=["row_id"], errors="ignore")
    if not numbers.empty:
        lines.append("Numeric columns (count, mean, min, max):")
        lines.append(numbers.describe().loc[["count", "mean", "min", "max"]].round(2).to_string())

    for column in df.select_dtypes(exclude="number").columns:
        if 1 < df[column].nunique() <= 20:                       # a short list of categories
            counts = df[column].value_counts().head(10)
            lines.append(f"Rows per {column}: " + ", ".join(f"{k}: {v}" for k, v in counts.items()))

    lines.append(f"First {sample_rows} rows:")
    lines.append(df.head(sample_rows).to_string(index=False))
    return "\n".join(lines)


def make_client(api_key):
    """Create the AI client for the provider chosen above."""
    return genai.Client(api_key=api_key)


def ask_ai(question, df, api_key=None, history=None, client=None):
    """Ask one question about the data. Returns the answer as text.

    history: the earlier chat, a list of {"role": ..., "content": ...} dictionaries.
    client: can be passed in for testing, so no real network call is made.
    """
    if client is None:
        if not api_key:
            return "No API key found. See the Ask AI page for how to add one."
        client = make_client(api_key)

    messages = [
        {"role": "user", "content": SYSTEM_PROMPT + "\n\n" + build_data_summary(df)},
    ]
    messages += history or []
    messages.append({"role": "user", "content": question})

    try:
        # Gemini uses "model" instead of "assistant" for AI responses.
        contents = []
        for message in messages:
            role = message["role"]
            if role == "assistant":
                role = "model"
            contents.append({
                "role": role,
                "parts": [{"text": message["content"]}]
            })

        response = client.models.generate_content(
            model=AI_SETTINGS[AI_PROVIDER]["model"],
            contents=contents,
            config=genai.types.GenerateContentConfig(
                temperature=0.2,
                system_instruction=SYSTEM_PROMPT
            ),
        )

    except errors.APIError as error:
        return f"The AI service returned an error: {error}"

    return response.text

