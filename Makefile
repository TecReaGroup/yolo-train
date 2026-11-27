UV ?= uv

.PHONY: install train train-v8n app camera video

install:
	$(UV) sync --locked

app:
	$(UV) run --no-sync python -m yolo_train app

train: train-v8n

train-v8n:
	$(UV) run --no-sync python -m yolo_train train

camera:
	$(UV) run --no-sync python -m yolo_train camera

video:
	$(UV) run --no-sync python -m yolo_train video
