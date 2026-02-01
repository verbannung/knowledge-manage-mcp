import pytest
from pathlib import Path

from src.manager.model_manage import ModelManage
from src.manager.vector_database_manage import VectorDatabaseManage


FIXTURE_PATH = Path(__file__).parent / "fixture" / "sample_kb"


@pytest.fixture(scope="class")
def vector_db():
    """Setup vector database. Config initialized in conftest.py."""
    model = ModelManage.get_instance()
    return VectorDatabaseManage(model)


class TestVectorDatabase:

    @pytest.mark.asyncio
    async def test_index_knowledge_base(self, vector_db):
        total = await vector_db.index_knowledge_base(FIXTURE_PATH)
        assert total > 0

    @pytest.mark.asyncio
    async def test_search(self, vector_db):
        await vector_db.index_knowledge_base(FIXTURE_PATH)
        results = await vector_db.search("space V", k=5, kb_path=FIXTURE_PATH)
        assert len(results) > 0
