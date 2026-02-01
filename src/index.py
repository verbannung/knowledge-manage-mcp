"""Knowledge Base MCP Server (v1.x API).

Provides tools for indexing and searching knowledge bases.
"""

import argparse
import asyncio
from pathlib import Path

import mcp.types as types
from mcp.server import Server
from mcp.server.stdio import stdio_server

from src.config import init_config
from src.manager.model_manage import ModelManage
from src.manager.vector_database_manage import VectorDatabaseManage
from src.utils.log_util import logger

server = Server("knowledge-base-server")

_vector_db: VectorDatabaseManage | None = None


def _get_vector_db() -> VectorDatabaseManage:
    global _vector_db
    if _vector_db is None:
        model = ModelManage.get_instance()
        _vector_db = VectorDatabaseManage(model)
    return _vector_db


@server.list_prompts()
async def list_prompts() -> list[types.Prompt]:
    """List available prompts."""
    return [
        types.Prompt(
            name="index-knowledge-base",
            description="Index documents in a knowledge base directory for semantic search",
            arguments=[
                types.PromptArgument(
                    name="path",
                    description="Absolute path to the knowledge base directory",
                    required=True,
                )
            ],
        ),
        types.Prompt(
            name="search-knowledge",
            description="Search for information in the indexed knowledge base",
            arguments=[
                types.PromptArgument(
                    name="query",
                    description="Natural language search query",
                    required=True,
                )
            ],
        ),
    ]


@server.get_prompt()
async def get_prompt(name: str, arguments: dict | None) -> types.GetPromptResult:
    """Get a specific prompt."""
    if name == "index-knowledge-base":
        path = arguments.get("path", "") if arguments else ""
        return types.GetPromptResult(
            description="Index a knowledge base directory",
            messages=[
                types.PromptMessage(
                    role="user",
                    content=types.TextContent(
                        type="text",
                        text=f"Please index the knowledge base at: {path}\n\nUse the index_knowledge_base tool to scan all documents, split them into chunks, generate embeddings, and store them in a FAISS vector index.",
                    ),
                )
            ],
        )
    elif name == "search-knowledge":
        query = arguments.get("query", "") if arguments else ""
        return types.GetPromptResult(
            description="Search the knowledge base",
            messages=[
                types.PromptMessage(
                    role="user",
                    content=types.TextContent(
                        type="text",
                        text=f"Search the knowledge base for: {query}\n\nUse the search_knowledge tool to find relevant content using semantic similarity search.",
                    ),
                )
            ],
        )
    else:
        raise ValueError(f"Unknown prompt: {name}")


@server.list_tools()
async def list_tools() -> list[types.Tool]:
    return [
        types.Tool(
            name="index_knowledge_base",
            description="""Index all documents in a knowledge base directory.

Scans the specified directory, splits documents into chunks,
generates embeddings using Ollama, and stores them in a FAISS vector index.
Metadata is stored in SQLite for fast retrieval.""",
            inputSchema={
                "type": "object",
                "required": ["knowledge_path"],
                "properties": {
                    "knowledge_path": {
                        "type": "string",
                        "description": "Absolute path to the knowledge base directory to index.",
                    }
                },
            },
        ),
        types.Tool(
            name="search_knowledge",
            description="""Search for relevant content in the knowledge base using semantic similarity.

Converts your query into an embedding vector and searches the FAISS
index for similar document chunks. Results include the content, source file,
and location information.""",
            inputSchema={
                "type": "object",
                "required": ["query"],
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query in natural language.",
                    },
                    "knowledge_path": {
                        "type": "string",
                        "description": "Optional. Path to search in a specific knowledge base.",
                    },
                    "k": {
                        "type": "integer",
                        "description": "Maximum number of results to return (default: 5).",
                        "default": 5,
                    },
                    "threshold": {
                        "type": "number",
                        "description": "Maximum distance threshold for results (default: 2.0).",
                        "default": 2.0,
                    },
                },
            },
        ),
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[types.TextContent]:

    if name == "index_knowledge_base":
        knowledge_path = arguments.get("knowledge_path")
        if not knowledge_path:
            return [types.TextContent(type="text", text="Error: knowledge_path is required")]

        path = Path(knowledge_path)
        if not path.exists():
            return [types.TextContent(type="text", text=f"Error: Path does not exist: {knowledge_path}")]

        if not path.is_dir():
            return [types.TextContent(type="text", text=f"Error: Path is not a directory: {knowledge_path}")]

        logger.info(f"Indexing knowledge base: {knowledge_path}")

        vector_db = _get_vector_db()
        total_chunks = await vector_db.index_knowledge_base(path)

        return [types.TextContent(type="text", text=f"Successfully indexed {total_chunks} chunks from {knowledge_path}")]

    elif name == "search_knowledge":
        query = arguments.get("query")
        if not query or not query.strip():
            return [types.TextContent(type="text", text="Error: Query cannot be empty")]

        knowledge_path = arguments.get("knowledge_path")
        k = arguments.get("k", 5)
        threshold = arguments.get("threshold", 2.0)

        vector_db = _get_vector_db()
        kb_path = Path(knowledge_path) if knowledge_path else None
        results = await vector_db.search(query, k=k, threshold=threshold, kb_path=kb_path)

        if not results:
            return [types.TextContent(type="text", text="No relevant results found.")]

        # Format results
        output = []
        for i, r in enumerate(results, 1):
            heading_info = f" [{r.heading}]" if r.heading else ""
            output.append(f"""
## Result {i} (score: {r.score:.3f})
**Source:** {r.file_path}{heading_info}
**Position:** chunk {r.chunk_index}, chars {r.start_offset}-{r.end_offset}

{r.content}
""")

        return [types.TextContent(type="text", text="\n---\n".join(output))]

    else:
        return [types.TextContent(type="text", text=f"Unknown tool: {name}")]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Knowledge Base MCP Server")
    parser.add_argument(
        "--knowledge-paths",
        type=str,
        required=True,
        help="Comma-separated list of knowledge base directory paths",
    )
    parser.add_argument(
        "--ollama-base-url",
        type=str,
        default="http://localhost:11434",
        help="Ollama API base URL (default: http://localhost:11434)",
    )
    parser.add_argument(
        "--ollama-model",
        type=str,
        default="qwen3-embedding",
        help="Ollama embedding model name (default: qwen3-embedding)",
    )
    return parser.parse_args()


async def main():
    args = parse_args()

    # Parse knowledge paths from comma-separated string
    knowledge_paths = [Path(p.strip()) for p in args.knowledge_paths.split(",")]

    init_config(
        knowledge_paths=knowledge_paths,
        ollama_base_url=args.ollama_base_url,
        ollama_model=args.ollama_model,
    )
    logger.info("Starting Knowledge Base MCP Server...")

    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options(),
        )


def main_sync():
    asyncio.run(main())


if __name__ == "__main__":
    main_sync()