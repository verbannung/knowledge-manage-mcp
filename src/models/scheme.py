from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class FileMeta:
    """File metadata stored in SQLite."""
    file_path: str = ""
    knowledge_base: str = ""
    file_hash: str = ""
    chunk_count: int = 0
    indexed_at: datetime | None = None
    updated_at: datetime | None = None
    id: int | None = None


@dataclass
class ChunkMeta:
    """Chunk metadata for locating content in file."""
    chunk_id: str = ""              # UUID, links to FAISS metadata
    file_id: int = 0
    chunk_index: int = 0            # Which chunk (0, 1, 2...)
    start_offset: int = 0           # Character start position
    end_offset: int = 0             # Character end position
    page_number: int | None = None  # Page number (for PDF)
    heading: str | None = None      # Section heading (for Markdown)
    id: int | None = None


@dataclass
class SearchResult:
    """Search result with chunk location info."""
    content: str
    score: float
    # Location info
    file_path: str
    knowledge_base: str
    chunk_index: int
    start_offset: int
    end_offset: int
    page_number: int | None = None
    heading: str | None = None
