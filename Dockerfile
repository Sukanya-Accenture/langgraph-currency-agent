FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY agent.py langgraph.json ./
# GOOGLE_API_KEY is provided via the hosting platform's environment variables,
# not a committed .env file; this empty file just satisfies langgraph.json's
# "env" reference so the CLI doesn't fail looking for it.
RUN touch .env

EXPOSE 8000
CMD python -m langgraph_cli dev --host 0.0.0.0 --port ${PORT:-8000} --no-browser --no-reload --allow-blocking
