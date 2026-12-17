# Web chat in a container. See "Run with Docker" in the README.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /usr/local/bin/uv

WORKDIR /app

# Dependencies first, so code changes don't reinstall them.
COPY requirements.txt .
RUN uv pip install --system --no-cache -r requirements.txt

COPY .streamlit .streamlit
COPY app app
COPY ui ui
COPY cli.py .

# Run as a normal user. data/ holds conversations, documents and the search model.
RUN useradd --create-home --uid 1000 chatbot && mkdir data && chown chatbot data
USER chatbot
VOLUME /app/data

ENV PYTHONUNBUFFERED=1 \
    MEMORY_BACKEND=sqlite \
    # Listen on the container's network. docker run publishes the port on 127.0.0.1 only.
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_HEADLESS=true

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"

CMD ["streamlit", "run", "ui/streamlit_app.py"]
