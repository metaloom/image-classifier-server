#!/bin/bash

IMAGE_A="media/000000087038.jpg"
IMAGE_B="media/000000397133.jpg"

SERVER=localhost:8333

# Single image (multipart)
curl -X POST http://$SERVER/classify -F "file=@$IMAGE_A" -F "top_k=3"   | jq .

# Batch (multipart)
curl -X POST http://$SERVER/classify/batch \
  -F "files=@$IMAGE_A" -F "files=@$IMAGE_B" -F "top_k=3" | jq .


# Single image (base64 JSON)
jq -n --rawfile img <(base64 -w0 "$IMAGE_B") '{"image": $img, "top_k": 5}' | \
  curl -X POST http://$SERVER/classify/base64 \
    -H "Content-Type: application/json" \
    -d @- | jq .