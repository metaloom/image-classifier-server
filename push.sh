#!/bin/bash
set -o nounset
set -o errexit

VERSION="${VERSION:-1.0.0}"
TAG="${VERSION}"
PREFIX="metaloom"
IMAGE="$PREFIX/image-classifier-server:$TAG"

echo "$IMAGE"

CMD=docker
$CMD push "$IMAGE"
