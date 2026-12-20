#!/usr/bin/env bash
# Download the capstone data (cs-train / cs-production) into ./data
set -euo pipefail
tmp=$(mktemp -d)
git clone --depth 1 https://github.com/aavail/ai-workflow-capstone.git "$tmp"
mkdir -p data
cp -r "$tmp/cs-train" "$tmp/cs-production" data/
rm -rf "$tmp"
echo "data ready in ./data"
