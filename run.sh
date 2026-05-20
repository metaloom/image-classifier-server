#!/bin/bash

CMD=docker

$CMD run --rm \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    --device nvidia.com/gpu=0 --name image-classifier-server \
    -p 8333:8000 \
    metaloom/image-classifier-server:1.0.0