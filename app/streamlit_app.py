"""
Demo interface for the AI Document Classification & Routing System.

The interface holds NO model logic. It calls exactly what was evaluated and deployed:
    Local mode : predict() from src/predict.py (the same function as FastAPI and SageMaker)
    AWS mode   : the public API (API Gateway -> Lambda -> SageMaker), with API_URL and API_KEY from .env
    Compare tab: predict() with the three models side by side (local, calibrated probabilities)

Run from the project root:
    streamlit run app/streamlit_app.py
"""

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
import predict as predict_module           # noqa: E402
import preprocess                          # noqa: E402

MODEL_TITLES = {"baseline": "Baseline (TF-IDF + LR)", "scratch_transformer": "Transformer from scratch",
                "distilbert": "DistilBERT"}
HTTP_MEANING = {
    400: "Invalid input (checked by Lambda, the model was not called).",
    403: "Forbidden: the API key is missing or wrong.",
    429: "Too many requests: the usage plan limit was reached.",
    500: "Internal error while running the model.",
    503: "The model is starting up (cold start). Try again in a few seconds.",
    504: "API Gateway timed out (29 s).",
}


# ====================================================================== 1. loading (once per session)
@st.cache_resource
def load_config():
    return preprocess.load_config(PROJECT_ROOT / "config.yaml")


@st.cache_resource
def load_model(kind, version):
    """One predictor per kind, loaded once and reused (the models are read from disk only here)."""
    config = load_config()
    return predict_module.build_predictor(config, PROJECT_ROOT, kind, version)


def read_env():
    """
    API_URL and API_KEY: from .env (written by aws/deploy_api.py) on the laptop, or from the
    environment inside Docker (docker-compose passes only these two). Never shown in full.
    """
    import os
    from dotenv import dotenv_values
    values = {}
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        values = dict(dotenv_values(env_path))
    for name in ["API_URL", "API_KEY"]:
        if not values.get(name) and os.environ.get(name):
            values[name] = os.environ[name]
    return values


def masked(secret):
    if not secret:
        return "not set"
    return "…" + secret[-4:]


# ====================================================================== 2. the two ways to predict
def predict_local(subject, body, kind, version):
    """(status, result or error message, seconds). 400 for invalid input, like the API."""
    config = load_config()
    predictor = load_model(kind, version)
    started = time.perf_counter()
    try:
        result = predict_module.predict(subject, body, predictor=predictor, config=config)
        return 200, result, time.perf_counter() - started
    except ValueError as error:
        return 400, str(error), time.perf_counter() - started


def predict_aws(subject, body, api_url, api_key, timeout):
    """(status, result or error message, seconds, retry_after) from the public API."""
    payload = json.dumps({"subject": subject, "body": body}).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["x-api-key"] = api_key
    request = urllib.request.Request(api_url, data=payload, headers=headers, method="POST")
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body_text = response.read().decode("utf-8")
            return response.status, json.loads(body_text), time.perf_counter() - started, None
    except urllib.error.HTTPError as error:
        text = error.read().decode("utf-8")
        try:
            message = json.loads(text).get("error") or json.loads(text).get("message") or text
        except (json.JSONDecodeError, AttributeError):
            message = text
        return error.code, message, time.perf_counter() - started, error.headers.get("Retry-After")
    except (urllib.error.URLError, TimeoutError) as error:
        return 0, f"Could not reach the API: {error}", time.perf_counter() - started, None


# ====================================================================== 3. showing a result
def show_result(result, seconds, threshold, compact=False):
    """The response of the SRS (section 4.2), shown for a person."""
    type_info = result["type"]
    if result["needs_review"]:
        st.warning(f"Needs review: the first department's confidence is below {threshold}", icon="🟠")
    else:
        st.success("Routed automatically", icon="🟢")

    left, right = st.columns(2)
    left.metric("Document type", type_info["label"])
    left.caption(f"{type_info['confidence']:.0%} confidence")
    right.metric("Response time", f"{seconds * 1000:.0f} ms" if seconds < 1 else f"{seconds:.1f} s")

    st.markdown("**Top departments**")
    for position, department in enumerate(result["departments"]):
        label = f"{position + 1}. {department['name']} · {department['confidence']:.1%}"
        st.progress(min(1.0, float(department["confidence"])), text=label)
    if not compact:
        st.caption(f"model_version: `{result['model_version']}`")


def show_error(status, message, retry_after=None):
    meaning = HTTP_MEANING.get(status, "")
    title = f"HTTP {status}" if status else "Connection error"
    st.error(f"**{title}**: {message}" + (f"\n\n{meaning}" if meaning and meaning not in message else ""))
    if retry_after:
        st.info(f"Retry-After: {retry_after} s. The endpoint keeps waking up in the background.")


# ====================================================================== 4. the page
def main():
    st.set_page_config(page_title="Ticket Routing Demo", page_icon="🎫", layout="wide")
    config = load_config()
    app_settings = config["app"]
    threshold = config["inference"]["review_threshold"]
    deployed = config["inference"]["model"]
    env = read_env()

    # ---- sidebar: where the request goes
    with st.sidebar:
        st.header("⚙️ Settings")
        mode = st.radio("Send the ticket to", ["☁️ AWS (public API)", "🖥️ Local (predict())"],
                        help="AWS: API Gateway → Lambda → SageMaker Serverless. Local: the same predict() on this laptop.")
        use_aws = mode.startswith("☁️")
        if use_aws:
            st.caption(f"API: `{env.get('API_URL') or 'not set'}`")
            st.caption(f"API key: `{masked(env.get('API_KEY'))}`")
            send_key = st.checkbox("Send the API key", value=True,
                                   help="Untick to show that API Gateway refuses requests without a key (403).")
            if not env.get("API_URL"):
                st.error("API_URL is not in .env: run python aws/deploy_api.py")
        st.divider()
        st.caption(f"Deployed model: `{deployed['version']}`")
        st.caption(f"Review threshold: {threshold}")
        st.caption("The first AWS call after a pause includes a cold start (~23 s).")

    st.title("🎫 AI Document Classification & Routing")
    st.caption("Type and department of a customer-support ticket, with a review flag when the model is not sure.")

    # ---- the ticket (shared by both tabs)
    if "subject" not in st.session_state:
        first = app_settings["examples"][0]
        st.session_state["subject"] = first["subject"]
        st.session_state["body"] = first["body"]

    st.markdown("**Examples**")
    example_columns = st.columns(len(app_settings["examples"]))
    for column, example in zip(example_columns, app_settings["examples"]):
        if column.button(example["name"], use_container_width=True):
            st.session_state["subject"] = example["subject"]
            st.session_state["body"] = example["body"]
            st.rerun()

    st.text_input("Subject (optional)", key="subject")
    st.text_area("Body", key="body", height=130)
    subject = st.session_state["subject"]
    body = st.session_state["body"]

    tab_predict, tab_compare, tab_about = st.tabs(["🔮 Predict", "⚖️ Compare models (local)", "📊 About the models"])

    # ---- tab 1: one prediction, local or AWS
    with tab_predict:
        if st.button("Predict", type="primary"):
            if use_aws and not env.get("API_URL"):
                st.error("API_URL is not in .env: run python aws/deploy_api.py, or switch to Local in the sidebar.")
                st.stop()
            if use_aws:
                with st.spinner("Calling the API… (a cold start can take ~23 s)"):
                    status, result, seconds, retry_after = predict_aws(
                        subject, body, env.get("API_URL", ""), env.get("API_KEY") if send_key else None,
                        app_settings["api_timeout_seconds"])
            else:
                with st.spinner("Running predict() on this laptop…"):
                    status, result, seconds = predict_local(subject, body, deployed["kind"], deployed["version"])
                    retry_after = None
            st.caption(f"Answered by: {'AWS' if use_aws else 'this laptop'} · HTTP {status} · {seconds:.2f} s")
            if status == 200:
                show_result(result, seconds, threshold)
                with st.expander("Raw JSON response"):
                    st.json(result)
            else:
                show_error(status, result, retry_after)

    # ---- tab 2: the three models on the same ticket
    with tab_compare:
        st.caption("The same ticket through the three selected models on this laptop, with calibrated "
                   "probabilities. Only the baseline is deployed on AWS (Final Report §8).")
        if st.button("Compare the three models"):
            columns = st.columns(3)
            for column, (kind, version) in zip(columns, app_settings["compare_models"].items()):
                with column:
                    st.subheader(MODEL_TITLES[kind])
                    try:
                        with st.spinner("Loading the model (first time only)…"):
                            status, result, seconds = predict_local(subject, body, kind, version)
                    except (FileNotFoundError, ImportError, OSError) as error:
                        st.warning(f"Model not available on this machine: {error}")
                        continue
                    if status == 200:
                        show_result(result, seconds, threshold, compact=True)
                    else:
                        show_error(status, result)

    # ---- tab 3: the numbers behind the models
    with tab_about:
        st.markdown("""
**Test results** (2,436 tickets, each model scored once)

| Model | Type macro F1 | Dept. macro F1 | Dept. accuracy | Dept. top-3 | Dept. ECE |
|---|---|---|---|---|---|
| Baseline (deployed) | 0.804 | **0.305** | 0.358 | 0.690 | 0.062 |
| Transformer from scratch | 0.793 | 0.270 | 0.344 | 0.673 | 0.063 |
| DistilBERT | **0.809** | 0.292 | **0.408** | **0.747** | **0.033** |
| Random / 3 most frequent | 0.250 | 0.100 | 0.171 | 0.630 | |

- On macro F1 the three models are tied within noise; DistilBERT is better on accuracy, top-3 and calibration.
- Department macro F1 stops near 0.30 for all three: five departments use almost the same words.
- The baseline is deployed: 8 MB, cold start 22.7 s through the whole AWS chain, answer identical to this laptop.
""")


if __name__ == "__main__":
    main()
