import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Depends, HTTPException, status, BackgroundTasks, Request
from fastapi.responses import JSONResponse
from fastapi.security import OAuth2PasswordRequestForm
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from datetime import timedelta
from auth import (
    Token,
    RoleChecker,
    authenticate_user,
    create_access_token,
    auth_settings,
    User,
)
from database import init_db, ROLE_LIMITS, add_tokens_used, create_user, hash_password

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class Settings(BaseSettings):
    model_path: str = "models"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()


class Message(BaseModel):
    role: str
    content: str


class UserCreate(BaseModel):
    username: str
    password: str
    role: str = "base"


class PredictRequest(BaseModel):
    messages: list[Message] = Field(..., min_length=1)


class PredictResponse(BaseModel):
    prediction: str
    processing_time_ms: float
    tokens_used_in_request: int
    total_tokens_used: int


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

    def predict(self, messages: list[dict]) -> tuple[str, int]:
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

        input_tokens = len(model_inputs.input_ids[0])
        output_ids = generated_ids[0][input_tokens:]
        output_tokens = len(output_ids)
        total_tokens = input_tokens + output_tokens

        response = self.tokenizer.decode(output_ids, skip_special_tokens=True)
        return response, total_tokens


ml_models = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    model = MLModel(settings.model_path)
    model.load()
    ml_models["model"] = model
    yield
    ml_models.clear()


app = FastAPI(lifespan=lifespan)


@app.post("/token", response_model=Token)
async def login_for_access_token(form_data: OAuth2PasswordRequestForm = Depends()):
    user = authenticate_user(form_data.username, form_data.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    access_token_expires = timedelta(minutes=auth_settings.access_token_expire_minutes)
    access_token = create_access_token(
        data={"sub": user.username}, expires_delta=access_token_expires
    )
    return {"access_token": access_token, "token_type": "bearer"}


@app.post("/register")
async def register(user_data: UserCreate):
    hashed_password = hash_password(user_data.password)
    role = user_data.role if user_data.role != "enterprise" else "base"

    success = create_user(user_data.username, hashed_password, role)
    if not success:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Username already registered",
        )
    return {"message": "User created successfully"}


def get_model():
    return ml_models.get("model")


def log_prediction(user: User, prediction: str):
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
    current_user: User = Depends(RoleChecker(["base", "pro", "enterprise"])),
    model: MLModel = Depends(get_model),
):
    limit = ROLE_LIMITS.get(current_user.role, 0)
    if current_user.tokens_used >= limit:
        raise HTTPException(
            status_code=403,
            detail=f"Token limit exceeded. You used {current_user.tokens_used}/{limit} tokens.",
        )

    start_time = time.time()

    messages = [{"role": msg.role, "content": msg.content} for msg in request.messages]
    prediction, used_tokens = model.predict(messages)

    background_tasks.add_task(add_tokens_used, current_user.username, used_tokens)

    process_time = (time.time() - start_time) * 1000

    return PredictResponse(
        prediction=prediction,
        processing_time_ms=process_time,
        tokens_used_in_request=used_tokens,
        total_tokens_used=current_user.tokens_used + used_tokens,
    )
