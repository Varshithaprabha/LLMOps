FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN python -m llmops.ingest && python -m llmops.prompts
EXPOSE 8000
# Pass the key at runtime: docker run -e GROQ_API_KEY=... -p 8000:8000 christassist
CMD ["uvicorn", "llmops.app:app", "--host", "0.0.0.0", "--port", "8000"]
