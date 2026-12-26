FROM python:3.12-slim
WORKDIR /app
ENV PIP_NO_CACHE_DIR=1 MOFMIND_ROOT=/app
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch
COPY pyproject.toml README.md ./
COPY mofmind ./mofmind
RUN pip install -e .
COPY configs ./configs
COPY data/manuals ./data/manuals
EXPOSE 8000
CMD ["python", "-m", "mofmind.cli", "serve", "--host", "0.0.0.0"]
