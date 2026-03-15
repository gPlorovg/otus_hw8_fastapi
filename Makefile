.PHONY: install run lint test build docker-run docker-stop logs docker-test

PORT ?= 8080
IMAGE := advanced-fastapi-app

install:
	uv sync

init-model:
	uv run python init_model.py

run:
	uv run uvicorn main:app --reload --host 127.0.0.1 --port $(PORT)

lint:
	uv run ruff check --fix .

test:
	uv run pytest -v

build:
	docker build --target prod -t $(IMAGE) .
	docker build --target test -t $(IMAGE)-test .

docker-test:
	docker run --rm $(IMAGE)-test

docker-run:
	docker run -d --name $(IMAGE)-container -p $(PORT):8080 -v $(CURDIR)/models:/app/models $(IMAGE)

docker-stop:
	docker stop $(IMAGE)-container || true
	docker rm $(IMAGE)-container || true

logs:
	docker logs -f $(IMAGE)-container
