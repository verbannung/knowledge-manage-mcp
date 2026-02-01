import uuid
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownTextSplitter

from src.config import get_config
from src.models.scheme import FileMeta, ChunkMeta, SearchResult
from src.manager.model_manage import ModelManage
from src.manager.sql_lite_manage import SqlLiteManage
from src.utils.file_util import calculate_sha256, get_files_recursively
from src.utils.log_util import logger


KNOWLEDGE_DIR = ".knowledge"
DB_NAME = "meta.db"
INDEX_NAME = "index.faiss"


class VectorDatabaseManage:
    """FAISS vector database management with chunk tracking. Distributed storage per knowledge_path."""

    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200

    def __init__(self, model_manage: ModelManage) -> None:
        self.model_manage = model_manage
        # Store FAISS index and SqlLiteManage per knowledge_path
        self._indexes: dict[Path, FAISS | None] = {}
        self._sql_managers: dict[Path, SqlLiteManage] = {}

    def _get_knowledge_dir(self, kb_path: Path) -> Path:
        """Get .knowledge directory for a knowledge base path."""
        return kb_path / KNOWLEDGE_DIR

    def _get_index_path(self, kb_path: Path) -> Path:
        """Get FAISS index directory for a knowledge base path."""
        return self._get_knowledge_dir(kb_path)

    def _get_db_path(self, kb_path: Path) -> Path:
        """Get SQLite database path for a knowledge base path."""
        return self._get_knowledge_dir(kb_path)

    def _get_sql_manager(self, kb_path: Path) -> SqlLiteManage:
        """Get or create SqlLiteManage for a knowledge base path."""
        if kb_path not in self._sql_managers:
            db_path = self._get_db_path(kb_path)
            db_path.mkdir(parents=True, exist_ok=True)
            self._sql_managers[kb_path] = SqlLiteManage(db_path)
        return self._sql_managers[kb_path]

    def _get_faiss_index(self, kb_path: Path) -> FAISS | None:
        """Get FAISS index for a knowledge base path."""
        return self._indexes.get(kb_path)

    def _set_faiss_index(self, kb_path: Path, index: FAISS | None) -> None:
        """Set FAISS index for a knowledge base path."""
        self._indexes[kb_path] = index

    async def initialize(self, kb_path: Path) -> None:
        """Initialize FAISS index for a knowledge base path."""
        index_dir = self._get_index_path(kb_path)
        index_dir.mkdir(parents=True, exist_ok=True)
        index_file = index_dir / INDEX_NAME

        if index_file.exists():
            logger.info(f"Loading FAISS index from: {index_dir}")
            index = FAISS.load_local(
                str(index_dir),
                self.model_manage.embeddings,
                allow_dangerous_deserialization=True
            )
            self._set_faiss_index(kb_path, index)
            logger.info(f"FAISS index loaded for: {kb_path}")
        else:
            logger.info(f"FAISS index not found for {kb_path}, will create when documents added")
            self._set_faiss_index(kb_path, None)

    async def initialize_all(self) -> None:
        """Initialize FAISS indexes for all knowledge paths."""
        for kb_path in get_config().knowledge_paths:
            await self.initialize(kb_path)

    def _save_index(self, kb_path: Path) -> None:
        """Save FAISS index to disk."""
        index = self._get_faiss_index(kb_path)
        if index is not None:
            index_dir = self._get_index_path(kb_path)
            index.save_local(str(index_dir))
            logger.info(f"FAISS index saved to: {index_dir}")

    def _split_document(self, content: str, file_path: Path) -> list[tuple[str, int, int, str | None]]:
        """
        Split document into chunks.
        Returns: list of (content, start_offset, end_offset, heading)
        """
        ext = file_path.suffix.lower()

        if ext == ".md":
            return self._split_markdown(content)
        else:
            # Treat entire file as one chunk
            logger.debug(f"Non-markdown file: {ext}, treating as single chunk")
            return [(content, 0, len(content), None)]

    def _split_markdown(self, content: str) -> list[tuple[str, int, int, str | None]]:
        """Split markdown with offset tracking."""
        splitter = MarkdownTextSplitter(
            chunk_size=self.CHUNK_SIZE,
            chunk_overlap=self.CHUNK_OVERLAP,
        )
        docs = splitter.create_documents([content])

        chunks = []
        current_pos = 0

        for doc in docs:
            chunk_content = doc.page_content
            start = content.find(chunk_content, current_pos)
            if start == -1:
                start = current_pos
            end = start + len(chunk_content)

            heading = None
            for line in chunk_content.split("\n"):
                if line.startswith("#"):
                    heading = line.strip()
                    break

            chunks.append((chunk_content, start, end, heading))
            current_pos = start + 1

        return chunks

    async def index_file(self, file_path: Path, kb_path: Path) -> int:
        """
        Index a single file.
        Returns: number of chunks indexed
        """
        if not file_path.exists():
            logger.warning(f"File not found: {file_path}")
            return 0

        file_path_str = str(file_path)
        file_hash = calculate_sha256(file_path)
        sql_manager = self._get_sql_manager(kb_path)

        # Check if file changed
        if not sql_manager.is_file_changed(file_path_str, file_hash):
            logger.debug(f"File unchanged, skipping: {file_path}")
            return 0

        logger.info(f"Indexing file: {file_path}")

        # Read content
        try:
            content = file_path.read_text(encoding="utf-8")
        except Exception as e:
            logger.error(f"Failed to read file {file_path}: {e}")
            return 0

        # Split into chunks
        chunk_data = self._split_document(content, file_path)
        if not chunk_data:
            logger.debug(f"No chunks generated from: {file_path}")
            return 0

        # Save file meta
        file_meta = FileMeta(
            file_path=file_path_str,
            knowledge_base=kb_path.name,
            file_hash=file_hash,
            chunk_count=len(chunk_data),
        )
        file_id = sql_manager.save_file_meta(file_meta)

        # Prepare chunks and documents
        chunk_metas = []
        documents = []

        for idx, (chunk_content, start, end, heading) in enumerate(chunk_data):
            chunk_id = str(uuid.uuid4())

            chunk_metas.append(ChunkMeta(
                chunk_id=chunk_id,
                file_id=file_id,
                chunk_index=idx,
                start_offset=start,
                end_offset=end,
                heading=heading,
            ))

            documents.append(Document(
                page_content=chunk_content,
                metadata={"chunk_id": chunk_id}
            ))

        # Save chunks to SQLite
        sql_manager.save_chunks(file_id, chunk_metas)

        # Add to FAISS
        index = self._get_faiss_index(kb_path)
        if index is None:
            index = FAISS.from_documents(documents, self.model_manage.embeddings)
            self._set_faiss_index(kb_path, index)
        else:
            index.add_documents(documents)

        # Save index
        self._save_index(kb_path)

        logger.info(f"Indexed {len(chunk_metas)} chunks from: {file_path}")
        return len(chunk_metas)

    async def index_knowledge_base(self, kb_path: Path) -> int:
        """
        Index all files in a knowledge base path.
        Returns: total number of chunks indexed
        """
        if not kb_path.exists():
            logger.warning(f"Knowledge base not found: {kb_path}")
            return 0

        # Initialize index for this kb_path
        await self.initialize(kb_path)

        logger.info(f"Indexing knowledge base: {kb_path}")

        files = get_files_recursively(kb_path)
        total_chunks = 0

        for file_path in files:
            chunks = await self.index_file(file_path, kb_path)
            total_chunks += chunks

        logger.info(f"Indexing complete for {kb_path}. Total chunks: {total_chunks}")
        return total_chunks

    async def index_all(self) -> int:
        """Index all knowledge bases."""
        total = 0
        for kb_path in get_config().knowledge_paths:
            total += await self.index_knowledge_base(kb_path)
        return total

    async def search(
        self,
        query: str,
        k: int = 10,
        threshold: float = 2.0,
        kb_path: Path | None = None
    ) -> list[SearchResult]:
        """
        Search for similar documents.
        If kb_path is None, search all knowledge bases.
        Returns: list of SearchResult with location info
        """
        all_results = []

        # Determine which knowledge bases to search
        if kb_path:
            kb_paths = [kb_path]
        else:
            kb_paths = get_config().knowledge_paths

        for path in kb_paths:
            index = self._get_faiss_index(path)
            if index is None:
                continue

            # FAISS search
            results_with_score = index.similarity_search_with_score(query, k=k)

            # Filter by threshold
            filtered = [(doc, score) for doc, score in results_with_score if score <= threshold]

            if not filtered:
                continue

            chunk_ids = [doc.metadata.get("chunk_id") for doc, _ in filtered if doc.metadata.get("chunk_id")]

            # Get chunk and file info from SQLite
            sql_manager = self._get_sql_manager(path)
            chunks_info = sql_manager.get_chunks_with_file_info(chunk_ids)

            for doc, score in filtered:
                chunk_id = doc.metadata.get("chunk_id")
                if chunk_id not in chunks_info:
                    continue

                chunk_meta, file_meta = chunks_info[chunk_id]

                all_results.append(SearchResult(
                    content=doc.page_content,
                    score=score,
                    file_path=file_meta.file_path,
                    knowledge_base=file_meta.knowledge_base,
                    chunk_index=chunk_meta.chunk_index,
                    start_offset=chunk_meta.start_offset,
                    end_offset=chunk_meta.end_offset,
                    page_number=chunk_meta.page_number,
                    heading=chunk_meta.heading,
                ))

        # Sort by score and return top k
        all_results.sort(key=lambda r: r.score)
        return all_results[:k]
