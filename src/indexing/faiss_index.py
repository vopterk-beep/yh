"""
FAISS index building and management for vector similarity search.

This edited version fixes mapping mismatches that produced `Chunk not found:` warnings
and returned 0 results. It keeps two consistent mappings:
 - faiss_id_to_chunk_id: int -> str
 - chunk_id_to_metadata: str -> ChunkMetadata

It also saves/loads those mappings in the metadata file.
"""

import faiss
import numpy as np
import pickle
import os
from typing import List, Tuple, Dict, Any
import logging
from pathlib import Path

from src.config import settings
from src.models.schemas import ChunkMetadata
from src.indexing.embeddings import EmbeddingGenerator

logger = logging.getLogger(__name__)


class FAISSIndexManager:
    """Manages FAISS index creation, saving, and searching."""
    
    def __init__(self, embedding_dim: int = None):
        self.embedding_dim = embedding_dim
        self.index = None
        # mapping: faiss_internal_id (int) -> chunk_id (str)
        self.faiss_id_to_chunk_id: Dict[int, str] = {}
        # mapping: chunk_id (str) -> ChunkMetadata
        self.chunk_id_to_metadata: Dict[str, ChunkMetadata] = {}
        # keep list for backward compatibility / saving
        self.chunks_metadata: List[ChunkMetadata] = []
        
    def build_hnsw_index(self, embeddings: np.ndarray, 
                        chunks: List[ChunkMetadata]) -> None:
        """
        Build HNSW index for fast approximate nearest neighbor search.
        
        Args:
            embeddings: Numpy array of embeddings [num_chunks, embedding_dim]
            chunks: List of chunk metadata objects (must align with embeddings order)
        """
        if embeddings.size == 0:
            logger.warning("No embeddings provided for index building")
            return
            
        self.embedding_dim = embeddings.shape[1]
        logger.info(f"Building HNSW index with {len(embeddings)} vectors, dim={self.embedding_dim}")
        
        # Create HNSW index
        self.index = faiss.IndexHNSWFlat(self.embedding_dim, settings.faiss_m)
        self.index.hnsw.efConstruction = settings.faiss_ef_construction
        
        # Add embeddings to index
        self.index.add(embeddings.astype("float32"))

        # Map implicit FAISS IDs (0..N-1) → chunk_id
        self.faiss_id_to_chunk_id = {i: chunks[i].chunk_id for i in range(len(chunks))}
        # Build chunk_id -> metadata dict for fast lookup
        self.chunk_id_to_metadata = {chunk.chunk_id: chunk for chunk in chunks}
        self.chunks_metadata = chunks

        logger.info(f"HNSW index built successfully. Total vectors: {self.index.ntotal}")
    
    def build_ivf_index(self, embeddings: np.ndarray, 
                       chunks: List[ChunkMetadata], nlist: int = 100) -> None:
        """
        Build IVF index for larger datasets.
        """
        if embeddings.size == 0:
            return
            
        self.embedding_dim = embeddings.shape[1]
        logger.info(f"Building IVF index with {len(embeddings)} vectors")
        
        # Create quantizer and IVF index
        quantizer = faiss.IndexFlatL2(self.embedding_dim)
        self.index = faiss.IndexIVFFlat(quantizer, self.embedding_dim, nlist)
        
        # Train the index
        self.index.train(embeddings.astype('float32'))
        
        # Add embeddings with explicit ids (0..N-1)
        ids = np.arange(len(chunks)).astype("int64")
        self.index.add_with_ids(embeddings.astype("float32"), ids)

        # Keep consistent mappings
        self.faiss_id_to_chunk_id = {i: chunks[i].chunk_id for i in range(len(chunks))}
        self.chunk_id_to_metadata = {chunk.chunk_id: chunk for chunk in chunks}
        self.chunks_metadata = chunks

        logger.info(f"IVF index built successfully. Total vectors: {self.index.ntotal}")
    
    def search(self, query_embedding: np.ndarray, top_k: int = 50) -> List[Tuple[str, float]]:
        """
        Search for similar chunks using the FAISS index.
        
        Args:
            query_embedding: Query embedding vector [1, embedding_dim]
            top_k: Number of top results to return
            
        Returns:
            List of (chunk_id, similarity_score) tuples
        """
        if self.index is None:
            raise ValueError("Index not built. Call build_index first.")
        
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        
        # Set search parameters for HNSW
        if hasattr(self.index, 'hnsw'):
            self.index.hnsw.efSearch = settings.faiss_ef_search
        
        # Search the index
        distances, indices = self.index.search(query_embedding.astype('float32'), top_k)
        
        results: List[Tuple[str, float]] = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue
            chunk_id = self.faiss_id_to_chunk_id.get(int(idx))
            if chunk_id is None:
                logger.warning(f"FAISS returned id {idx} which is not present in faiss_id_to_chunk_id mapping")
                continue
            meta = self.chunk_id_to_metadata.get(chunk_id)
            if meta is None:
                logger.warning(f"Chunk id {chunk_id} returned by FAISS not found in chunk_id_to_metadata")
                continue
            # Note: FAISS returns distances for many index types; if you used inner product
            # or normalized vectors you may wish to convert distance -> similarity.
            results.append((chunk_id, float(dist)))
        
        return results
    
    def get_chunk_by_id(self, chunk_id: str) -> ChunkMetadata:
        """Get chunk metadata by chunk ID using dict lookup (fast)."""
        meta = self.chunk_id_to_metadata.get(chunk_id)
        if meta is None:
            raise ValueError(f"Chunk not found: {chunk_id}")
        return meta
    
    def save_index(self, index_dir: str = None) -> None:
        """Save FAISS index and metadata to disk."""
        index_dir = index_dir or settings.index_dir
        os.makedirs(index_dir, exist_ok=True)
        
        # Save FAISS index
        index_path = os.path.join(index_dir, "faiss_index.bin")
        faiss.write_index(self.index, index_path)
        
        # Save metadata
        metadata_path = os.path.join(index_dir, "index_metadata.pkl")
        # Keep the chunks list serializable
        metadata = {
            "faiss_id_to_chunk_id": self.faiss_id_to_chunk_id,
            "chunks_metadata": self.chunks_metadata,
            "embedding_dim": self.embedding_dim,
            "model_name": getattr(self, 'model_name', settings.embedding_model)
        }
        
        with open(metadata_path, "wb") as f:
            pickle.dump(metadata, f)
        
        logger.info(f"Index saved to {index_dir}")
    
    def load_index(self, index_dir: str = None) -> None:
        """Load FAISS index and metadata from disk."""
        index_dir = index_dir or settings.index_dir
        
        # Load FAISS index
        index_path = os.path.join(index_dir, "faiss_index.bin")
        if not os.path.exists(index_path):
            raise FileNotFoundError(f"Index file not found: {index_path}")
        
        self.index = faiss.read_index(index_path)
        
        # Load metadata
        metadata_path = os.path.join(index_dir, "index_metadata.pkl")
        with open(metadata_path, "rb") as f:
            metadata = pickle.load(f)
        
        # Restore mappings
        self.faiss_id_to_chunk_id = metadata.get("faiss_id_to_chunk_id", {})
        self.chunks_metadata = metadata.get("chunks_metadata", [])
        # rebuild chunk_id_to_metadata dict for quick lookups
        self.chunk_id_to_metadata = {chunk.chunk_id: chunk for chunk in self.chunks_metadata}
        self.embedding_dim = metadata.get("embedding_dim", self.embedding_dim)
        
        logger.info(f"Index loaded from {index_dir}")
        logger.info(f"Index contains {self.index.ntotal} vectors")


class VectorSearchEngine:
    """High-level vector search interface combining embeddings and FAISS."""
    
    def __init__(self):
        self.embedding_generator = EmbeddingGenerator()
        self.index_manager = FAISSIndexManager(self.embedding_generator.embedding_dim)
        self._index_built = False
    
    def build_index_from_chunks(self, chunks: List[ChunkMetadata]) -> None:
        """Build complete search index from text chunks."""
        logger.info("Building vector search index...")
        
        # Generate embeddings
        embeddings, chunks_with_ids = self.embedding_generator.encode_chunks(chunks)
        
        # Build FAISS index
        if len(embeddings) < 1000:
            # Use HNSW for smaller datasets
            self.index_manager.build_hnsw_index(embeddings, chunks_with_ids)
        else:
            # Use IVF for larger datasets
            nlist = min(int(np.sqrt(len(embeddings))), 1000)
            self.index_manager.build_ivf_index(embeddings, chunks_with_ids, nlist=nlist)
        
        self._index_built = True
        logger.info("Vector search index built successfully")
    
    def search_similar_chunks(self, query: str, top_k: int = 50) -> List[ChunkMetadata]:
        """
        Search for chunks similar to the query.
        """
        if not self._index_built:
            raise ValueError("Index not built. Call build_index_from_chunks first.")
        
        # Generate query embedding
        query_embedding = self.embedding_generator.encode_texts([query])
        
        # Search index
        results = self.index_manager.search(query_embedding, top_k)
        
        # Convert to ChunkMetadata objects
        similar_chunks = []
        for chunk_id, score in results:
            try:
                chunk = self.index_manager.get_chunk_by_id(chunk_id)
                # Add similarity score as an attribute
                chunk.similarity_score = score
                similar_chunks.append(chunk)
            except ValueError:
                logger.warning(f"Chunk not found: {chunk_id}")
                continue
        
        return similar_chunks
    
    def save_index(self) -> None:
        """Save the complete search index."""
        self.index_manager.save_index()
    
    def load_index(self) -> None:
        """Load the complete search index."""
        self.index_manager.load_index()
        self._index_built = True


def main():
    """Build and test the vector search index."""
    from src.etl.text_processor import TextProcessor
    
    # Load chunks
    processor = TextProcessor()
    chunks = processor.load_chunks_metadata()
    
    if not chunks:
        logger.error("No chunks found. Run data ingestion first.")
        return
    
    # Build search engine
    search_engine = VectorSearchEngine()
    search_engine.build_index_from_chunks(chunks)
    
    # Save index
    search_engine.save_index()
    
    # Test search
    test_queries = [
        "good battery life",
        "sound quality",
        "easy to use",
        "value for money"
    ]
    
    for query in test_queries:
        print(f"\nQuery: '{query}'")
        results = search_engine.search_similar_chunks(query, top_k=3)
        
        for i, chunk in enumerate(results):
            score = getattr(chunk, 'similarity_score', 0)
            print(f"{i+1}. Score: {score:.3f} | {chunk.text[:80]}...")


if __name__ == "__main__":
    main()
