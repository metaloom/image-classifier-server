#!/bin/bash
set -o nounset
set -o errexit

VERSION="${VERSION:-1.0.0}"
TAG="${VERSION}"
PREFIX="metaloom"
IMAGE="$PREFIX/image-classifier-server:$TAG"

#CMD=podman
CMD=docker

echo "$IMAGE"
$CMD build \
    --file Containerfile \
    --build-arg="VERSION=$VERSION" \
    -t "$IMAGE" \
    --progress plain \
    .