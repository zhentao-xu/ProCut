FROM python:3.12-slim
WORKDIR /project
COPY --from=ghcr.io/astral-sh/uv:0.13.0 /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock PYPI.md README.md LICENSE ./
COPY src/ src/
RUN useradd --create-home researcher
COPY --chown=researcher examples/ examples/
RUN uv sync --locked --extra notebook --no-cache
ENV PATH="/project/.venv/bin:$PATH"
COPY docs/ docs/
COPY scripts/check_notebook.py scripts/
USER researcher
EXPOSE 8888
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--no-browser", "--notebook-dir=.", "examples/example_gsm8k.ipynb"]
