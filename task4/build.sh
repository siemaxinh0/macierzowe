#!/bin/sh
# Kompilacja na macOS/Linux (na Windows: build.ps1).
cd "$(dirname "$0")" && mkdir -p bin || exit 1
g++ -O2 -std=c++17 -o bin/hmat hmat.cpp || exit 1
echo "OK: bin/hmat"
