# /// script
# requires-python = ">=3.9"
# dependencies = [
#     "streamlit==1.37.0",
#     "requests>=2.32.0",
# ]
# ///

import json
import os
import re
from typing import Optional

import requests
import streamlit as st

STREAMLIT_TITLE = "Prompt Tuning Lab: Letter Count"
MODEL_ID = "google/gemma-3-4b-it"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
SUPPORT_TICKET = (
    "Wie oft kommt der Buchstabe v im Wort Volkswagen vor?"
)
EXPECTED_JSON = {"letter_count": 2}
INITIAL_PROMPT = (
    "You are a concise assistant helping Volkswagen Group architects practice prompt design. "
    "When asked about the word 'Volkswagen', count how many times the letter 'v' appears, without "
    "distinguishing between uppercase or lowercase. Respond ONLY with minified JSON in the form {\"letter_count\": <number>} with the correct count."
)


def get_secret(key: str, default: Optional[str] = None) -> Optional[str]:
    """Lookup a secret from Streamlit secrets or environment variables."""
    try:
        value = st.secrets[key]
        if value:
            return value
    except Exception:
        # Streamlit raises when no secrets.toml is configured; fall back to env.
        pass
    return os.getenv(key, default)


def build_headers(api_key: str) -> dict:
    """Return OpenRouter-compliant HTTP headers."""
    site_url = get_secret("OPENROUTER_SITE_URL", "http://localhost:8501")
    site_name = get_secret("OPENROUTER_SITE_NAME", "Prompt Lab")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "HTTP-Referer": site_url,
        "X-Title": site_name,
    }
    return headers


def call_openrouter(system_prompt: str, api_key: str) -> tuple[Optional[str], Optional[str]]:
    """Send the crafted prompt to OpenRouter and return (content, error)."""
    payload = {
        "model": MODEL_ID,
        "messages": [
            {"role": "system", "content": system_prompt.strip()},
            {"role": "user", "content": SUPPORT_TICKET},
        ],
        "temperature": 0.2,
        "max_tokens": 300,
    }
    try:
        response = requests.post(
            OPENROUTER_URL,
            headers=build_headers(api_key),
            json=payload,
            timeout=30,
        )
    except requests.RequestException as exc:
        return None, f"Request failed: {exc}"

    if response.status_code >= 400:
        return None, f"OpenRouter returned {response.status_code}: {response.text}"

    try:
        data = response.json()
        content = data["choices"][0]["message"]["content"].strip()
        return content, None
    except (KeyError, ValueError, IndexError) as exc:
        return None, f"Unexpected response shape: {exc}. Raw: {response.text}"


def extract_json_block(text: str) -> Optional[dict]:
    """Try to extract the first JSON object from the model output."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    snippet = match.group(0)
    try:
        return json.loads(snippet)
    except json.JSONDecodeError:
        return None


def evaluate_output(raw_text: str) -> tuple[str, str]:
    """Return (status, details) after comparing output to expected JSON."""
    parsed = extract_json_block(raw_text)
    if not parsed:
        return (
            "Needs work",
            "No valid JSON object detected. Ensure the model responds with JSON only.",
        )

    if parsed == EXPECTED_JSON:
        return ("Success", "Great! The JSON exactly matches the expected letter count.")

    return (
        "Almost",
        "JSON detected but values differ. Target: {\"letter_count\": 2}.",
    )


st.set_page_config(page_title=STREAMLIT_TITLE, page_icon="🛠️")
st.title(STREAMLIT_TITLE)

st.markdown(
    """
    Welcome! Your goal is to refine the system prompt so that the model returns **only**
    the JSON below when it answers the question. Start with the draft prompt, iterate,
    and rerun until the evaluation shows *Success*.
    """
)

with st.expander("Frage", expanded=True):
    st.write(SUPPORT_TICKET)

st.markdown("### Target output")
st.code(json.dumps(EXPECTED_JSON, indent=2))

st.markdown("### Draft prompt")
prompt_text = st.text_area("System prompt", INITIAL_PROMPT, height=180)

api_key = get_secret("OPENROUTER_API_KEY")
if not api_key:
    st.warning(
        "Add your OpenRouter key to Streamlit secrets (`OPENROUTER_API_KEY`) or set "
        "it as an environment variable before running."
    )

run_clicked = st.button("Run model", disabled=not api_key)

if "history" not in st.session_state:
    st.session_state.history = []

if run_clicked and api_key:
    with st.spinner("Contacting OpenRouter..."):
        output, error = call_openrouter(prompt_text, api_key)
    if error:
        st.error(error)
    elif output:
        status, details = evaluate_output(output)
        record = {
            "prompt": prompt_text,
            "output": output,
            "status": status,
            "details": details,
        }
        st.session_state.history.insert(0, record)

if st.session_state.history:
    st.markdown("### Attempts")
    for attempt in st.session_state.history[:5]:
        with st.container(border=True):
            st.markdown(f"**Result:** {attempt['status']} — {attempt['details']}")
            st.markdown("**Prompt used:**")
            st.code(attempt["prompt"], language="markdown")
            st.markdown("**Model output:**")
            st.code(attempt["output"])
else:
    st.info("Run the model to see your attempts here.")
