"""
OLAP and Column-Oriented Storage Protocols.
Extracted from Martin Kleppmann, "Designing Data-Intensive Applications" (2018).
Chapter 3: Storage and Retrieval
"""

from typing import Any, Protocol


class ColumnarStorageEngine(Protocol):
    """
    Protocol for local-first Analytical Processing (OLAP).
    Optimized for vector-processing and high-compression aggregations.
    (DuckDB will serve as the concrete adapter for this port).
    """

    def execute_vectorized_query(self, query: str) -> Any: ...

    def load_parquet_partition(self, file_path: str) -> None: ...
