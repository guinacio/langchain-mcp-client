FROM ghcr.io/astral-sh/uv:0.11-python3.13-trixie-slim

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_NO_DEV=1 UV_PYTHON_DOWNLOADS=never

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-install-project

COPY .streamlit .streamlit
COPY app.py ./
COPY streamlit_mcp_playground streamlit_mcp_playground
RUN uv sync --locked

# The app writes nothing to disk, so it does not need to own its files.
RUN useradd --create-home app
USER app

EXPOSE 8501
HEALTHCHECK --start-period=30s CMD ["/app/.venv/bin/python", "-c", "import urllib.request as r; r.urlopen('http://localhost:8501/_stcore/health', timeout=3)"]

# 0.0.0.0 is needed inside a container. The app then turns off commands, keys from the environment, private addresses
# and OAuth. docker-compose.yml publishes the port on this computer only.
CMD ["/app/.venv/bin/streamlit", "run", "app.py", "--server.address", "0.0.0.0", "--browser.serverAddress", "localhost", "--server.headless", "true"]
