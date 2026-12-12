"""
Vector Database for Hybrid-RAG Medical Report Generation.

Provides FAISS-based vector storage and retrieval for medical image features.
"""

import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch

from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class VectorRecord:
    """Record stored in vector database."""

    id: str
    vector: np.ndarray
    metadata: Dict[str, Any]


class VectorDatabase(ABC):
    """Abstract base class for vector databases."""

    @abstractmethod
    def add(self, vectors: np.ndarray, ids: List[str], metadata: List[Dict] = None):
        """Add vectors to the database."""
        pass

    @abstractmethod
    def search(
        self,
        query: np.ndarray,
        k: int = 10,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Search for similar vectors."""
        pass

    @abstractmethod
    def save(self, path: str):
        """Save database to disk."""
        pass

    @abstractmethod
    def load(self, path: str):
        """Load database from disk."""
        pass


class FAISSVectorDB(VectorDatabase):
    """
    FAISS-based vector database implementation.

    Supports multiple index types for efficient similarity search:
    - Flat: Exact search, suitable for small datasets
    - IVF: Inverted file index for larger datasets
    - IVF-PQ: Product quantization for memory efficiency
    - HNSW: Hierarchical navigable small world graph

    Args:
        dimension: Vector dimension
        index_type: Type of FAISS index
        metric: Distance metric ('cosine', 'l2', 'ip')
        nlist: Number of clusters for IVF indices
        nprobe: Number of clusters to search
        m: Number of subquantizers for PQ
        nbits: Bits per subquantizer
        use_gpu: Whether to use GPU
    """

    def __init__(
        self,
        dimension: int = 512,
        index_type: str = "IVF-PQ",
        metric: str = "cosine",
        nlist: int = 100,
        nprobe: int = 10,
        m: int = 32,
        nbits: int = 8,
        use_gpu: bool = False,
    ):
        self.dimension = dimension
        self.index_type = index_type
        self.metric = metric
        self.nlist = nlist
        self.nprobe = nprobe
        self.m = m
        self.nbits = nbits
        self.use_gpu = use_gpu

        self.index = None
        self.id_map: Dict[int, str] = {}
        self.metadata_map: Dict[str, Dict] = {}
        self._initialized = False

        self._create_index()

    def _create_index(self):
        """Create FAISS index based on configuration."""
        import faiss

        # Determine metric
        if self.metric == "cosine":
            # For cosine similarity, we use inner product on normalized vectors
            self.metric_type = faiss.METRIC_INNER_PRODUCT
        elif self.metric == "l2":
            self.metric_type = faiss.METRIC_L2
        elif self.metric == "ip":
            self.metric_type = faiss.METRIC_INNER_PRODUCT
        else:
            raise ValueError(f"Unknown metric: {self.metric}")

        # Create index based on type
        if self.index_type == "Flat":
            self.index = faiss.IndexFlatIP(self.dimension) if self.metric == "cosine" else faiss.IndexFlatL2(self.dimension)
            logger.info(f"Created Flat index with {self.metric} metric")

        elif self.index_type == "IVF":
            quantizer = faiss.IndexFlatIP(self.dimension) if self.metric == "cosine" else faiss.IndexFlatL2(self.dimension)
            self.index = faiss.IndexIVFFlat(
                quantizer, self.dimension, self.nlist, self.metric_type
            )
            logger.info(f"Created IVF index with {self.nlist} clusters")

        elif self.index_type == "IVF-PQ":
            quantizer = faiss.IndexFlatIP(self.dimension) if self.metric == "cosine" else faiss.IndexFlatL2(self.dimension)
            self.index = faiss.IndexIVFPQ(
                quantizer, self.dimension, self.nlist, self.m, self.nbits, self.metric_type
            )
            logger.info(f"Created IVF-PQ index with {self.nlist} clusters, m={self.m}")

        elif self.index_type == "HNSW":
            self.index = faiss.IndexHNSWFlat(self.dimension, 32)
            logger.info("Created HNSW index")

        else:
            raise ValueError(f"Unknown index type: {self.index_type}")

        # Move to GPU if requested
        if self.use_gpu and torch.cuda.is_available():
            try:
                res = faiss.StandardGpuResources()
                self.index = faiss.index_cpu_to_gpu(res, 0, self.index)
                logger.info("Moved index to GPU")
            except Exception as e:
                logger.warning(f"Failed to move index to GPU: {e}")

        self._initialized = True

    def _normalize(self, vectors: np.ndarray) -> np.ndarray:
        """Normalize vectors for cosine similarity."""
        if self.metric == "cosine":
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = vectors / (norms + 1e-8)
        return vectors.astype(np.float32)

    def add(
        self,
        vectors: np.ndarray,
        ids: List[str],
        metadata: Optional[List[Dict]] = None,
    ):
        """
        Add vectors to the database.

        Args:
            vectors: Vector array of shape (N, D)
            ids: List of unique identifiers
            metadata: Optional list of metadata dictionaries
        """
        if isinstance(vectors, torch.Tensor):
            vectors = vectors.cpu().numpy()

        vectors = self._normalize(vectors)
        n = len(vectors)

        # Train index if needed (for IVF indices)
        if hasattr(self.index, 'is_trained') and not self.index.is_trained:
            logger.info("Training index...")
            train_size = min(n, self.nlist * 39)  # Recommended training size
            self.index.train(vectors[:train_size])

        # Add vectors
        start_idx = self.index.ntotal
        self.index.add(vectors)

        # Store ID and metadata mappings
        for i, item_id in enumerate(ids):
            self.id_map[start_idx + i] = item_id
            if metadata and i < len(metadata):
                self.metadata_map[item_id] = metadata[i]

        logger.info(f"Added {n} vectors, total: {self.index.ntotal}")

    def search(
        self,
        query: np.ndarray,
        k: int = 10,
    ) -> Tuple[List[str], np.ndarray, List[Dict]]:
        """
        Search for similar vectors.

        Args:
            query: Query vector of shape (D,) or (N, D)
            k: Number of results to return

        Returns:
            Tuple of (ids, distances, metadata_list)
        """
        if isinstance(query, torch.Tensor):
            query = query.cpu().numpy()

        # Handle single query
        if query.ndim == 1:
            query = query.reshape(1, -1)

        query = self._normalize(query)

        # Set nprobe for IVF indices
        if hasattr(self.index, 'nprobe'):
            self.index.nprobe = self.nprobe

        # Search
        distances, indices = self.index.search(query, k)

        # Convert to lists
        result_ids = []
        result_metadata = []

        for idx in indices[0]:
            if idx >= 0 and idx in self.id_map:
                item_id = self.id_map[idx]
                result_ids.append(item_id)
                result_metadata.append(self.metadata_map.get(item_id, {}))
            else:
                result_ids.append(None)
                result_metadata.append({})

        return result_ids, distances[0], result_metadata

    def search_batch(
        self,
        queries: np.ndarray,
        k: int = 10,
    ) -> List[Tuple[List[str], np.ndarray, List[Dict]]]:
        """
        Batch search for similar vectors.

        Args:
            queries: Query vectors of shape (N, D)
            k: Number of results per query

        Returns:
            List of search results
        """
        if isinstance(queries, torch.Tensor):
            queries = queries.cpu().numpy()

        queries = self._normalize(queries)

        if hasattr(self.index, 'nprobe'):
            self.index.nprobe = self.nprobe

        distances, indices = self.index.search(queries, k)

        results = []
        for i in range(len(queries)):
            result_ids = []
            result_metadata = []

            for j, idx in enumerate(indices[i]):
                if idx >= 0 and idx in self.id_map:
                    item_id = self.id_map[idx]
                    result_ids.append(item_id)
                    result_metadata.append(self.metadata_map.get(item_id, {}))
                else:
                    result_ids.append(None)
                    result_metadata.append({})

            results.append((result_ids, distances[i], result_metadata))

        return results

    def get_vector(self, id: str) -> Optional[np.ndarray]:
        """
        Get vector by ID.

        Args:
            id: Vector ID

        Returns:
            Vector or None if not found
        """
        for idx, stored_id in self.id_map.items():
            if stored_id == id:
                return self.index.reconstruct(idx)
        return None

    def get_metadata(self, id: str) -> Optional[Dict]:
        """
        Get metadata by ID.

        Args:
            id: Vector ID

        Returns:
            Metadata dictionary or None
        """
        return self.metadata_map.get(id)

    def save(self, path: str, keep_gpu: bool = True):
        """
        Save database to disk.

        Args:
            path: Directory path to save to
            keep_gpu: Whether to restore GPU state after saving (default: True).
                     If True and the index was on GPU, it will be moved back to GPU after saving.
        """
        import faiss

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        # Track if index was on GPU
        was_on_gpu = self.use_gpu and torch.cuda.is_available()

        # Move to CPU for saving if on GPU
        if was_on_gpu:
            index_to_save = faiss.index_gpu_to_cpu(self.index)
        else:
            index_to_save = self.index

        try:
            # Save index
            faiss.write_index(index_to_save, str(path / "index.faiss"))

            # Save mappings
            with open(path / "id_map.json", "w") as f:
                json.dump({str(k): v for k, v in self.id_map.items()}, f)

            with open(path / "metadata_map.json", "w") as f:
                json.dump(self.metadata_map, f)

            # Save config
            config = {
                "dimension": self.dimension,
                "index_type": self.index_type,
                "metric": self.metric,
                "nlist": self.nlist,
                "nprobe": self.nprobe,
                "m": self.m,
                "nbits": self.nbits,
            }
            with open(path / "config.json", "w") as f:
                json.dump(config, f)

            logger.info(f"Saved vector database to {path}")
        finally:
            # Restore GPU state if requested and it was originally on GPU
            if keep_gpu and was_on_gpu:
                try:
                    res = faiss.StandardGpuResources()
                    self.index = faiss.index_cpu_to_gpu(res, 0, index_to_save)
                    logger.info("Restored index to GPU after saving")
                except Exception as e:
                    logger.warning(f"Failed to restore index to GPU after saving: {e}")
                    # Keep CPU index if GPU restoration fails
                    self.index = index_to_save

    def load(self, path: str):
        """
        Load database from disk.

        Args:
            path: Directory path to load from
        """
        import faiss

        path = Path(path)

        # Load index
        self.index = faiss.read_index(str(path / "index.faiss"))

        # Move to GPU if configured
        if self.use_gpu and torch.cuda.is_available():
            try:
                res = faiss.StandardGpuResources()
                self.index = faiss.index_cpu_to_gpu(res, 0, self.index)
            except Exception as e:
                logger.warning(f"Failed to move index to GPU: {e}")

        # Load mappings
        with open(path / "id_map.json", "r") as f:
            self.id_map = {int(k): v for k, v in json.load(f).items()}

        with open(path / "metadata_map.json", "r") as f:
            self.metadata_map = json.load(f)

        # Load config
        with open(path / "config.json", "r") as f:
            config = json.load(f)
            self.dimension = config["dimension"]
            self.index_type = config["index_type"]
            self.metric = config["metric"]
            self.nlist = config["nlist"]
            self.nprobe = config["nprobe"]
            self.m = config.get("m", 32)
            self.nbits = config.get("nbits", 8)

        logger.info(f"Loaded vector database from {path}, {self.index.ntotal} vectors")

    def __len__(self) -> int:
        """Return number of vectors in database."""
        return self.index.ntotal if self.index else 0

    @property
    def ntotal(self) -> int:
        """Return total number of vectors."""
        return self.index.ntotal if self.index else 0
