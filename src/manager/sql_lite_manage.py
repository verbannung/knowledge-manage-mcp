import sqlite3
from datetime import datetime
from pathlib import Path

from src.models.scheme import FileMeta, ChunkMeta
from src.utils.log_util import logger


class SqlLiteManage:
    """SQLite storage for file and chunk metadata."""

    DB_NAME = "meta.db"

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path / self.DB_NAME
        self._init_db()

    def _init_db(self) -> None:
        """Initialize database tables."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        with self._get_connection() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS file_meta (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    file_path TEXT UNIQUE NOT NULL,
                    knowledge_base TEXT NOT NULL,
                    file_hash TEXT NOT NULL,
                    chunk_count INTEGER DEFAULT 0,
                    indexed_at TIMESTAMP,
                    updated_at TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS chunk_meta (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chunk_id TEXT UNIQUE NOT NULL,
                    file_id INTEGER NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    start_offset INTEGER NOT NULL,
                    end_offset INTEGER NOT NULL,
                    page_number INTEGER,
                    heading TEXT,
                    FOREIGN KEY (file_id) REFERENCES file_meta(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_chunk_id ON chunk_meta(chunk_id);
                CREATE INDEX IF NOT EXISTS idx_file_id ON chunk_meta(file_id);
            """)
        logger.info(f"SQLite database initialized: {self.db_path}")

    def _get_connection(self) -> sqlite3.Connection:
        """Get database connection with row factory."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn


    def get_file_meta(self, file_path: str) -> FileMeta | None:
        """Get file metadata by path."""
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM file_meta WHERE file_path = ?",
                (file_path,)
            ).fetchone()

            if row is None:
                return None

            return FileMeta(
                id=row["id"],
                file_path=row["file_path"],
                knowledge_base=row["knowledge_base"],
                file_hash=row["file_hash"],
                chunk_count=row["chunk_count"],
                indexed_at=row["indexed_at"],
                updated_at=row["updated_at"],
            )

    def save_file_meta(self, meta: FileMeta) -> int:
        """Save or update file metadata. Returns file_id."""
        now = datetime.now().isoformat()

        with self._get_connection() as conn:
            existing = conn.execute(
                "SELECT id FROM file_meta WHERE file_path = ?",
                (meta.file_path,)
            ).fetchone()

            if existing:
                conn.execute("""
                    UPDATE file_meta
                    SET file_hash = ?, chunk_count = ?, updated_at = ?
                    WHERE id = ?
                """, (meta.file_hash, meta.chunk_count, now, existing["id"]))
                return existing["id"]
            else:
                cursor = conn.execute("""
                    INSERT INTO file_meta (file_path, knowledge_base, file_hash, chunk_count, indexed_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, (meta.file_path, meta.knowledge_base, meta.file_hash, meta.chunk_count, now, now))
                return cursor.lastrowid

    def delete_file_meta(self, file_path: str) -> None:
        """Delete file metadata and associated chunks (CASCADE)."""
        with self._get_connection() as conn:
            conn.execute("DELETE FROM file_meta WHERE file_path = ?", (file_path,))

    def is_file_changed(self, file_path: str, current_hash: str) -> bool:
        """Check if file has changed by comparing hash."""
        meta = self.get_file_meta(file_path)
        if meta is None:
            return True  # New file
        return meta.file_hash != current_hash

    # ============ Chunk Meta Operations ============

    def save_chunks(self, file_id: int, chunks: list[ChunkMeta]) -> None:
        """Save chunk metadata. Deletes existing chunks first."""
        with self._get_connection() as conn:
            # Delete old chunks
            conn.execute("DELETE FROM chunk_meta WHERE file_id = ?", (file_id,))

            # Insert new chunks
            conn.executemany("""
                INSERT INTO chunk_meta (chunk_id, file_id, chunk_index, start_offset, end_offset, page_number, heading)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, [
                (c.chunk_id, file_id, c.chunk_index, c.start_offset, c.end_offset, c.page_number, c.heading)
                for c in chunks
            ])

    def get_chunk_by_id(self, chunk_id: str) -> ChunkMeta | None:
        """Get chunk metadata by chunk_id."""
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM chunk_meta WHERE chunk_id = ?",
                (chunk_id,)
            ).fetchone()

            if row is None:
                return None

            return ChunkMeta(
                id=row["id"],
                chunk_id=row["chunk_id"],
                file_id=row["file_id"],
                chunk_index=row["chunk_index"],
                start_offset=row["start_offset"],
                end_offset=row["end_offset"],
                page_number=row["page_number"],
                heading=row["heading"],
            )

    def get_chunks_by_file(self, file_id: int) -> list[ChunkMeta]:
        """Get all chunks for a file."""
        with self._get_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM chunk_meta WHERE file_id = ? ORDER BY chunk_index",
                (file_id,)
            ).fetchall()

            return [
                ChunkMeta(
                    id=row["id"],
                    chunk_id=row["chunk_id"],
                    file_id=row["file_id"],
                    chunk_index=row["chunk_index"],
                    start_offset=row["start_offset"],
                    end_offset=row["end_offset"],
                    page_number=row["page_number"],
                    heading=row["heading"],
                )
                for row in rows
            ]

    def get_chunks_with_file_info(self, chunk_ids: list[str]) -> dict[str, tuple[ChunkMeta, FileMeta]]:
        """Get chunks with their file info. For search result assembly."""
        if not chunk_ids:
            return {}

        placeholders = ",".join("?" * len(chunk_ids))
        query = f"""
            SELECT c.*, f.file_path, f.knowledge_base, f.file_hash, f.chunk_count, f.indexed_at, f.updated_at
            FROM chunk_meta c
            JOIN file_meta f ON c.file_id = f.id
            WHERE c.chunk_id IN ({placeholders})
        """

        result = {}
        with self._get_connection() as conn:
            rows = conn.execute(query, chunk_ids).fetchall()

            for row in rows:
                chunk = ChunkMeta(
                    id=row["id"],
                    chunk_id=row["chunk_id"],
                    file_id=row["file_id"],
                    chunk_index=row["chunk_index"],
                    start_offset=row["start_offset"],
                    end_offset=row["end_offset"],
                    page_number=row["page_number"],
                    heading=row["heading"],
                )
                file_meta = FileMeta(
                    id=row["file_id"],
                    file_path=row["file_path"],
                    knowledge_base=row["knowledge_base"],
                    file_hash=row["file_hash"],
                    chunk_count=row["chunk_count"],
                    indexed_at=row["indexed_at"],
                    updated_at=row["updated_at"],
                )
                result[row["chunk_id"]] = (chunk, file_meta)

        return result

    # ============ Query Operations ============

    def list_files_by_knowledge_base(self, kb_name: str) -> list[FileMeta]:
        """List all indexed files in a knowledge base."""
        with self._get_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM file_meta WHERE knowledge_base = ?",
                (kb_name,)
            ).fetchall()

            return [
                FileMeta(
                    id=row["id"],
                    file_path=row["file_path"],
                    knowledge_base=row["knowledge_base"],
                    file_hash=row["file_hash"],
                    chunk_count=row["chunk_count"],
                    indexed_at=row["indexed_at"],
                    updated_at=row["updated_at"],
                )
                for row in rows
            ]

    def list_all_files(self) -> list[FileMeta]:
        """List all indexed files."""
        with self._get_connection() as conn:
            rows = conn.execute("SELECT * FROM file_meta").fetchall()

            return [
                FileMeta(
                    id=row["id"],
                    file_path=row["file_path"],
                    knowledge_base=row["knowledge_base"],
                    file_hash=row["file_hash"],
                    chunk_count=row["chunk_count"],
                    indexed_at=row["indexed_at"],
                    updated_at=row["updated_at"],
                )
                for row in rows
            ]
