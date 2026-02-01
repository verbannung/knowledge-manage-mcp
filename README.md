# Knowledge Base MCP Server

A simple MCP server for building and searching your personal knowledge base using vector database.

> **Note:** This is a new project and still under optimization.

## Features

- Index documents from local directories
- Semantic search using FAISS vector database
- Chunk-based document splitting with metadata tracking
- SQLite for fast metadata retrieval
- Supports Markdown files

## Preview

![demo](show1.png)

## Usage

Add to your `.mcp.json`:

```json
{
  "mcpServers": {
    "knowledge-base": {
      "command": "uv",
      "args": [
        "run",
        "--directory",
        "/path/to/kownledge-manage-mcp",
        "python",
        "-m",
        "src.index",
        "--knowledge-paths",
        "/path/to/your/knowledge/base",
        "--ollama-model",
        "qwen3-embedding:8b"
      ]
    }
  }
}
```

## Requirements

- Python 3.14+
- Ollama with embedding model (default: qwen3-embedding)