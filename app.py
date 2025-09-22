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

STREAMLIT_TITLE = "Prompt Engineering Exercise: Letter Count"
MODEL_ID = "google/gemma-3-4b-it"
JUDGE_MODEL_ID = "openai/gpt-5"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
RESPONSES_URL = "https://openrouter.ai/api/alpha/responses"
EXPECTED_JSON = {"letter_count": 1}
INITIAL_PROMPT = (
    "Wie oft kommt der Buchstabe v im Wort Volkswagen vor?"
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


def _coalesce_message_content(message: dict) -> str:
    """Return textual content from an OpenRouter chat message payload."""
    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text" and item.get("text"):
                    parts.append(str(item["text"]))
                elif item.get("type") == "output_text" and item.get("text"):
                    parts.append(str(item["text"]))
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts).strip()
    return ""


def openrouter_chat(
    messages: list[dict],
    api_key: str,
    model_id: str,
    *,
    temperature: float = 0.2,
    max_tokens: int = 300,
    response_format: Optional[dict] = None,
) -> tuple[Optional[str], Optional[str]]:
    """Send a chat completion request to OpenRouter."""
    payload = {
        "model": model_id,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if response_format:
        payload["response_format"] = response_format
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
        message = data["choices"][0]["message"]
        content = _coalesce_message_content(message)
        if not content:
            return None, f"OpenRouter returned empty content. Raw: {response.text}"
        return content, None
    except (KeyError, ValueError, IndexError) as exc:
        return None, f"Unexpected response shape: {exc}. Raw: {response.text}"


def openrouter_responses(
    input_payload,
    api_key: str,
    model_id: str,
    *,
    max_output_tokens: int = 400,
    temperature: float = 0.0,
    response_format: Optional[dict] = None,
    reasoning: Optional[dict] = None,
) -> tuple[Optional[str], Optional[str], Optional[dict]]:
    """Invoke the Responses API Alpha and return (text, error, raw response)."""
    payload = {
        "model": model_id,
        "input": input_payload,
        "max_output_tokens": max_output_tokens,
        "temperature": temperature,
    }
    if response_format:
        payload["response_format"] = response_format
    if reasoning:
        payload["reasoning"] = reasoning
    try:
        response = requests.post(
            RESPONSES_URL,
            headers=build_headers(api_key),
            json=payload,
            timeout=30,
        )
    except requests.RequestException as exc:
        return None, f"Judge request failed: {exc}", None

    if response.status_code >= 400:
        return None, f"Responses API returned {response.status_code}: {response.text}", None

    try:
        data = response.json()
    except ValueError as exc:
        return None, f"Responses API returned invalid JSON: {exc}. Raw: {response.text}", None

    text = (data.get("output_text") or "").strip()
    if not text:
        text_parts: list[str] = []
        for item in data.get("output", []):
            if item.get("type") != "message":
                continue
            for part in item.get("content", []):
                if part.get("type") == "output_text" and part.get("text"):
                    text_parts.append(str(part["text"]))
        text = "".join(text_parts).strip()

    if not text and data.get("output"):
        summaries: list[str] = []
        for item in data["output"]:
            if item.get("type") == "reasoning":
                summaries.extend(item.get("summary", []))
        text = "\n".join(summaries).strip()

    if not text:
        return None, "Responses API returned empty content.", data

    return text, None, data


def call_openrouter(
    user_prompt: str, api_key: str
) -> tuple[Optional[str], Optional[str], list[dict]]:
    """Send the crafted prompt to OpenRouter and return (content, error, messages)."""
    messages = [{"role": "user", "content": user_prompt.strip()}]
    content, error = openrouter_chat(messages, api_key, MODEL_ID)
    return content, error, messages


def judge_attempt(
    user_prompt: str,
    model_output: str,
    evaluation_status: str,
    api_key: str,
) -> tuple[Optional[dict], Optional[str], Optional[dict], list[dict]]:
    """Use GPT-5 as a judge to grade an attempt."""
    judge_messages = [
        {
            "type": "message",
            "role": "system",
            "content": [
                {
                    "type": "input_text",
                    "text": (
                        "You are an impartial evaluator. Respond with raw JSON only—no "
                        "prose, no markdown, no code fences. The JSON must have exactly "
                        "the keys \"grade\" and \"comment\". The \"grade\" value must be "
                        "the single character 👍 or 👎. The \"comment\" value must be a "
                        "brief, single sentence with no quotes inside. If uncertain, "
                        "return 👎 with an explanation in the comment."
                    ),
                }
            ],
        },
        {
            "type": "message",
            "role": "user",
            "content": [
                {
                    "type": "input_text",
                    "text": (
                        "Assess whether the model output satisfies the target JSON "
                        "exactly.\n"
                        f"Target JSON: {json.dumps(EXPECTED_JSON, ensure_ascii=False)}\n"
                        f"User prompt: {user_prompt}\n"
                        f"Model output: {model_output}\n"
                        "Return only the JSON object described above. Give a thumbs up "
                        "only if the output matches the target JSON exactly and contains "
                        "nothing else."
                    ),
                }
            ],
        },
    ]
    json_schema = {
        "name": "judge_grade",
        "schema": {
            "type": "object",
            "properties": {
                "grade": {
                    "type": "string",
                    "enum": ["👍", "👎"],
                },
                "comment": {
                    "type": "string",
                    "description": "Short explanation." ,
                },
            },
            "required": ["grade", "comment"],
            "additionalProperties": False,
        },
    }

    raw, error, raw_response = openrouter_responses(
        judge_messages,
        api_key,
        JUDGE_MODEL_ID,
        max_output_tokens=900,
        temperature=0.0,
        response_format={"type": "json_schema", "json_schema": json_schema},
        reasoning={"effort": "medium"},
    )
    if error:
        fallback = {
            "grade": "👍" if evaluation_status == "Success" else "👎",
            "comment": "Fallback grade based on evaluation because judge request failed.",
        }
        return fallback, (
            f"{error}\nRaw response: {json.dumps(raw_response, ensure_ascii=False) if raw_response else 'None'}"
        ), raw_response, judge_messages

    if not raw:
        fallback = {
            "grade": "👍" if evaluation_status == "Success" else "👎",
            "comment": "Fallback grade based on evaluation because judge response was empty.",
        }
        return fallback, (
            "Judge returned an empty response."
            f" Raw response: {json.dumps(raw_response, ensure_ascii=False)}"
            if raw_response
            else "Judge returned an empty response."
        ), raw_response, judge_messages

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        data = extract_json_block(raw)
        if not data:
            fallback = {
                "grade": "👍" if evaluation_status == "Success" else "👎",
                "comment": "Fallback grade based on evaluation because judge response was invalid JSON.",
            }
            return fallback, f"Judge response was not valid JSON. Raw: {raw}", raw_response, judge_messages

    grade = data.get("grade")
    comment = data.get("comment", "")

    if grade not in {"👍", "👎"}:
        fallback = {
            "grade": "👍" if evaluation_status == "Success" else "👎",
            "comment": "Fallback grade based on evaluation because judge grade was invalid.",
        }
        return fallback, f"Invalid grade from judge: {grade}. Raw: {raw}", raw_response, judge_messages

    return {"grade": grade, "comment": comment.strip()}, None, raw_response, judge_messages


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
    Welcome! Your goal is to refine the user prompt so that the model returns **only**
    the JSON below. The model receives only this user prompt—pack every instruction
    into it and iterate until the evaluation shows *Success*.
    """
)

st.markdown("### Target output")
st.code(json.dumps(EXPECTED_JSON, indent=2))

st.markdown("### Draft prompt")
prompt_text = st.text_area("User prompt", INITIAL_PROMPT, height=180)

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
        output, error, messages = call_openrouter(prompt_text, api_key)
    if error:
        st.error(error)
    elif output:
        status, details = evaluate_output(output)
        auto_grade, judge_error, judge_raw, judge_input = judge_attempt(
            prompt_text,
            output,
            status,
            api_key,
        )
        record = {
            "prompt": prompt_text,
            "output": output,
            "status": status,
            "details": details,
            "messages": messages,
            "auto_grade": auto_grade,
            "auto_grade_error": judge_error,
            "auto_grade_raw": judge_raw,
            "auto_grade_input": judge_input,
            "user_grade": None,
        }
        st.session_state.history.insert(0, record)

if st.session_state.history:
    st.markdown("### Attempts")
    for idx, attempt in enumerate(st.session_state.history[:5]):
        with st.container(border=True):
            st.markdown(f"**Result:** {attempt['status']} — {attempt['details']}")

            auto_grade = attempt.get("auto_grade")
            if auto_grade:
                st.markdown(
                    f"**Auto grade:** {auto_grade['grade']} — {auto_grade['comment'] or 'No comment.'}"
                )
            if attempt.get("auto_grade_error"):
                st.markdown(f"**Auto grade error:** {attempt['auto_grade_error']}")

            if attempt.get("auto_grade_raw"):
                with st.expander("Judge raw response", expanded=False):
                    st.json(attempt["auto_grade_raw"])
            if attempt.get("auto_grade_input"):
                with st.expander("Judge request payload", expanded=False):
                    st.json(attempt["auto_grade_input"])

            user_grade = attempt.get("user_grade")
            if user_grade:
                st.markdown(
                    f"**Your grade:** {user_grade['grade']} — {user_grade['comment'] or 'No comment.'}"
                )

            st.markdown("**Request messages:**")
            st.json(attempt.get("messages", []))
            st.markdown("**User prompt used:**")
            st.code(attempt["prompt"], language="markdown")
            st.markdown("**Model output:**")
            st.code(attempt["output"])

            with st.form(key=f"manual-grade-{idx}"):
                grade_options = ["👍", "👎"]
                default_grade = (
                    grade_options.index(user_grade["grade"])
                    if user_grade and user_grade.get("grade") in grade_options
                    else 0
                )
                selected_grade = st.selectbox(
                    "Manual grade",
                    grade_options,
                    index=default_grade,
                    key=f"manual-grade-select-{idx}",
                )
                comment_default = user_grade.get("comment", "") if user_grade else ""
                comment = st.text_input(
                    "Manual comment",
                    value=comment_default,
                    key=f"manual-grade-comment-{idx}",
                )
                submitted = st.form_submit_button("Save manual grade")
                if submitted:
                    st.session_state.history[idx]["user_grade"] = {
                        "grade": selected_grade,
                        "comment": comment.strip(),
                    }
                    st.success("Manual grade saved.")
else:
    st.info("Run the model to see your attempts here.")
