import os
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer

# Загружаем переменные из .env файла
load_dotenv()


def download_model(
    model_id: str = "Qwen/Qwen2.5-0.5B-Instruct", save_directory: str = "models"
):
    token = os.getenv("HF_TOKEN")
    if token:
        print("Using HF_TOKEN from .env for authentication.")

    print(f"Downloading {model_id} and saving directly to folder: {save_directory} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, token=token)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, low_cpu_mem_usage=True, token=token
    )

    # Сохраняем модель локально в папке models
    tokenizer.save_pretrained(save_directory)
    model.save_pretrained(save_directory)
    print("Download and save complete.")


if __name__ == "__main__":
    download_model()
