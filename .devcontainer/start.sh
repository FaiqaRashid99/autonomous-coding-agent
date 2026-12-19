#!/usr/bin/env bash
pgrep -x ollama > /dev/null || (nohup ollama serve > /tmp/ollama.log 2>&1 &)
