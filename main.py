import time
import secrets
from contextlib import asynccontextmanager

from fastapi import FastAPI, Depends, HTTPException, status, BackgroundTasks, Request
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class Settings(BaseSettings):
    model_path: str = "models"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()


class Message(BaseModel):
    role: str
    content: str


class PredictRequest(BaseModel):
    messages: list[Message] = Field(..., min_length=1)


class PredictResponse(BaseModel):
    prediction: str
    processing_time_ms: float


class MLModel:
    def __init__(self, model_path: str):
        self.model_path = model_path
        self._ready = False
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = None
        self.tokenizer = None

    def load(self):
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path, local_files_only=True
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                dtype=torch.float16 if self.device == "cuda" else torch.float32,
                low_cpu_mem_usage=True,
                local_files_only=True,
            ).to(self.device)
            self.model.eval()
            self._ready = True
        except Exception as e:
            raise RuntimeError(
                f"Model not found at {self.model_path}. Run init_model.py first! Details: {str(e)}"
            )

    def predict(self, messages: list[dict]) -> str:
        if not self._ready:
            raise RuntimeError("Model is not fully loaded")

        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.device)

        with torch.no_grad():
            generated_ids = self.model.generate(
                **model_inputs, max_new_tokens=512, do_sample=True, temperature=0.7
            )

        generated_ids = [
            output_ids[len(input_ids) :]
            for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]

        response = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[
            0
        ]
        return response


ml_models = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    model = MLModel(settings.model_path)
    model.load()
    ml_models["model"] = model
    yield
    ml_models.clear()


app = FastAPI(lifespan=lifespan)
security = HTTPBasic()


def get_current_username(credentials: HTTPBasicCredentials = Depends(security)):
    if not (
        secrets.compare_digest(credentials.username, "admin")
        and secrets.compare_digest(credentials.password, "password")
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized",
            headers={"WWW-Authenticate": "Basic"},
        )
    return credentials.username


def get_model():
    return ml_models.get("model")


def log_prediction(user: str, prediction: str):
    pass


@app.exception_handler(RuntimeError)
async def runtime_exception_handler(request: Request, exc: RuntimeError):
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"message": str(exc)},
    )


@app.get("/health")
async def health_check():
    is_model_loaded = "model" in ml_models and ml_models["model"]._ready
    return {"status": "ok", "model_loaded": is_model_loaded}


@app.post("/predict", response_model=PredictResponse)
async def predict(
    request: PredictRequest,
    background_tasks: BackgroundTasks,
    user: str = Depends(get_current_username),
    model: MLModel = Depends(get_model),
):
    start_time = time.time()

    messages = [{"role": msg.role, "content": msg.content} for msg in request.messages]
    prediction = model.predict(messages)

    background_tasks.add_task(log_prediction, user, prediction)
    process_time = (time.time() - start_time) * 1000
    return PredictResponse(prediction=prediction, processing_time_ms=process_time)
