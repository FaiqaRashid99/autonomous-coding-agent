#!/usr/bin/env bash
set -e

pip install -r requirements.txt pytest pytest-asyncio ruff mypy

sudo apt-get update -y && sudo apt-get install -y zstd
curl -fsSL https://ollama.com/install.sh | sh
nohup ollama serve > /tmp/ollama.log 2>&1 &
sleep 5
ollama pull qwen2.5-coder:3b

if [ ! -f .env ]; then
  cp .env.example .env
  API_KEY_VALUE="$(openssl rand -hex 12)"
  sed -i "s/^LLM_PROVIDER=.*/LLM_PROVIDER=ollama/; s/^OLLAMA_MODEL=.*/OLLAMA_MODEL=qwen2.5-coder:3b/; s/^MAX_REVISION_CYCLES=.*/MAX_REVISION_CYCLES=2/; s/^MAX_DEBUG_ATTEMPTS=.*/MAX_DEBUG_ATTEMPTS=2/; s/^API_KEY=.*/API_KEY=${API_KEY_VALUE}/" .env
fi

echo "Setup done. Your dashboard API key is the API_KEY value in .env"
echo "Start the server with:  python -m uvicorn app.main:app --host 0.0.0.0 --port 8000"
