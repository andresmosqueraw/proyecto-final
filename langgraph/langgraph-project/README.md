uv init
uv add langgraph langchain langchain-openai
uv add "langgraph-cli[inmem]" --dev
uv add ipykernel --dev
uv run langgraph dev
uv pip install -e .