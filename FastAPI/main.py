import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Form, HTTPException

MODEL_ID = "google/medgemma-4b-it"
SYSTEM_PROMPT = (
    "You are a careful medical intake assistant. Gather symptoms, onset, "
    "duration, severity, medications, allergies, medical history, red flags, "
    "and relevant context. Ask one concise clarifying question at a time. "
    "Do not diagnose; advise urgent care for emergency warning signs."
)
SOAP_PROMPT = (
    "Create a structured S.O.A.P. medical intake summary from this interview. "
    "Use these sections: Subjective, Objective, Assessment, Plan. Include "
    "unknowns where information was not provided, and avoid inventing facts."
)

ml_models: dict[str, Any] = {}
sessions: dict[str, list[dict[str, Any]]] = {}


def _is_test_environment() -> bool:
    return os.environ.get("TEST_ENVIRONMENT", "false").lower() == "true"


def _initial_history() -> list[dict[str, Any]]:
    return [
        {
            "role": "system",
            "content": [{"type": "text", "text": SYSTEM_PROMPT}],
        }
    ]


def _move_inputs_to_device(inputs: Any, device: Any) -> Any:
    if hasattr(inputs, "to"):
        return inputs.to(device)

    if isinstance(inputs, dict):
        return {
            key: value.to(device) if hasattr(value, "to") else value
            for key, value in inputs.items()
        }

    return inputs


def _decode_new_tokens(processor: Any, outputs: Any, inputs: Any) -> str:
    if isinstance(inputs, dict) and "input_ids" in inputs:
        prompt_length = inputs["input_ids"].shape[-1]
        generated_tokens = outputs[0][prompt_length:]
    else:
        generated_tokens = outputs[0]

    return processor.decode(
        generated_tokens,
        skip_special_tokens=True,
    ).strip()


def load_model() -> None:
    from transformers import AutoModelForImageTextToText, AutoProcessor

    ml_models["processor"] = AutoProcessor.from_pretrained(MODEL_ID)
    ml_models["model"] = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        torch_dtype=__import__("torch").bfloat16,
        device_map="auto",
    )


def generate_ai_response(
    messages: list[dict[str, Any]],
    max_new_tokens: int,
) -> str:
    processor = ml_models.get("processor")
    model = ml_models.get("model")
    if processor is None or model is None:
        raise RuntimeError("Med-Gemma model is not loaded.")

    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs = _move_inputs_to_device(inputs, model.device)

    torch = __import__("torch")
    with torch.inference_mode():
        outputs = model.generate(**inputs, max_new_tokens=max_new_tokens)

    return _decode_new_tokens(processor, outputs, inputs)


@asynccontextmanager
async def lifespan(app_context: FastAPI):
    if not _is_test_environment():
        load_model()
    yield
    ml_models.clear()


app = FastAPI(
    title="Medical AI Intake Pipeline",
    description="Context-aware patient intake and S.O.A.P. report generation.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.post("/chat")
async def chat(user_id: str = Form(...), message: str = Form(...)):
    if not message.strip():
        raise HTTPException(status_code=400, detail="message cannot be empty")

    history = sessions.setdefault(user_id, _initial_history())
    history.append(
        {
            "role": "user",
            "content": [{"type": "text", "text": message.strip()}],
        }
    )

    try:
        response_text = generate_ai_response(history, max_new_tokens=150)
    except RuntimeError as exc:
        if not _is_test_environment():
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        response_text = "Mock response for internal test"

    history.append(
        {
            "role": "assistant",
            "content": [{"type": "text", "text": response_text}],
        }
    )
    return {"reply": response_text}


@app.post("/generate-report")
async def generate_report(user_id: str = Form(...)):
    history = sessions.get(user_id, _initial_history())
    report_messages = [
        *history,
        {
            "role": "user",
            "content": [{"type": "text", "text": SOAP_PROMPT}],
        },
    ]

    try:
        report = generate_ai_response(report_messages, max_new_tokens=500)
    except RuntimeError as exc:
        if not _is_test_environment():
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        report = "Mock SOAP Report"

    # Persistence Store
    import os, json, datetime
    report_dir = "/app/storage/reports/"
    os.makedirs(report_dir, exist_ok=True)
    timestamp = datetime.datetime.now().isoformat()
    file_path = os.path.join(report_dir, f"{user_id}.json")
    try:
        with open(file_path, "w") as f:
            json.dump({
                "user_id": user_id,
                "timestamp": timestamp,
                "report": report
            }, f, indent=2)
    except Exception as e:
        print(f"Failed to persist report: {e}")

    return {"soap_report": report}
