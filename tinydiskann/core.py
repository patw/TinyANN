import numpy as np
import heapq
import os
import struct
from typing import List, Tuple, Iterator

class TinyDiskANN:
    """Core implementation of TinyDiskANN vector search."""
    
    @staticmethod
    def train_codebooks(vectors: np.ndarray, m: int = 8, k: int = 256) -> List[np.ndarray]:
        """Train PQ codebooks from sample vectors.
        
        Args:
            vectors: Input vectors of shape (n_samples, dim)
            m: Number of subspaces
            k: Number of centroids per subspace
            
        Returns:
            List of codebooks, one per subspace
        """
        n_samples, dim = vectors.shape
        sub_dim = dim // m
        
        codebooks = []
        for i in range(m):
            subspace = vectors[:, i*sub_dim:(i+1)*sub_dim]
            # Better k-means initialization and more iterations
            # Normalize subspace for better convergence
            subspace = subspace / np.linalg.norm(subspace, axis=1, keepdims=True)
            
            # k-means++ initialization
            centroids = np.zeros((k, sub_dim))
            centroids[0] = subspace[np.random.randint(subspace.shape[0])]
            for i in range(1, k):
                distances = np.linalg.norm(subspace[:, None] - centroids[None, :i], axis=2)
                min_dists = np.min(distances, axis=1)
                # Handle case where all distances are zero
                if np.all(min_dists == 0):
                    centroids[i] = subspace[np.random.randint(subspace.shape[0])]
                else:
                    probs = min_dists / min_dists.sum()
                    centroids[i] = subspace[np.random.choice(subspace.shape[0], p=probs)]
            
            # More iterations with better stability
            for _ in range(100):
                distances = np.linalg.norm(subspace[:, None] - centroids[None], axis=2)
                labels = np.argmin(distances, axis=1)
                for j in range(k):
                    if np.any(labels == j):
                        centroids[j] = subspace[labels == j].mean(axis=0)
                    else:
                        # Reinitialize empty clusters
                        centroids[j] = subspace[np.random.randint(subspace.shape[0])]
                # Renormalize centroids with small epsilon
                norms = np.linalg.norm(centroids, axis=1, keepdims=True)
                norms[norms == 0] = 1e-10
                centroids = centroids / norms
            codebooks.append(centroids)
        return codebooks

    @staticmethod
    def quantize_vectors(vectors: np.ndarray, codebooks: List[np.ndarray]) -> np.ndarray:
        """Quantize vectors using trained codebooks.
        
        Args:
            vectors: Input vectors of shape (n_samples, dim)
            codebooks: List of codebooks from train_codebooks()
            
        Returns:
            Array of PQ codes of shape (n_samples, m)
        """
        n_samples, dim = vectors.shape
        m = len(codebooks)
        sub_dim = dim // m
        
        pq_codes = np.empty((n_samples, m), dtype=np.uint8)
        
        for i in range(m):
            subspace = vectors[:, i*sub_dim:(i+1)*sub_dim]
            distances = np.linalg.norm(subspace[:, None] - codebooks[i][None], axis=2)
            pq_codes[:, i] = np.argmin(distances, axis=1)
            
        return pq_codes

    @staticmethod
    def store_pq_codes(pq_codes: np.ndarray, codebooks: List[np.ndarray], disk_path: str):
        """Store PQ codes and codebooks to disk.
        
        Args:
            pq_codes: Array of PQ codes from quantize_vectors()
            codebooks: List of codebooks from train_codebooks()
            disk_path: Directory path to store files
        """
        os.makedirs(disk_path, exist_ok=True)
        
        # Save codebooks
        with open(os.path.join(disk_path, 'codebooks.bin'), 'wb') as f:
            # Write metadata: m, k, sub_dim
            m = len(codebooks)
            k, sub_dim = codebooks[0].shape
            f.write(struct.pack('III', m, k, sub_dim))
            
            # Write each codebook
            for cb in codebooks:
                f.write(cb.astype(np.float32).tobytes())
                
        # Save PQ codes
        with open(os.path.join(disk_path, 'vectors.pq'), 'wb') as f:
            # Write metadata: n_samples, m
            n_samples, m = pq_codes.shape
            f.write(struct.pack('II', n_samples, m))
            f.write(pq_codes.tobytes())

    @staticmethod
    def load_codebooks(disk_path: str) -> List[np.ndarray]:
        """Load codebooks from disk.
        
        Args:
            disk_path: Directory path containing codebooks.bin
            
        Returns:
            List of codebooks
        """
        with open(os.path.join(disk_path, 'codebooks.bin'), 'rb') as f:
            m, k, sub_dim = struct.unpack('III', f.read(12))
            codebooks = []
            for _ in range(m):
                data = np.frombuffer(f.read(k * sub_dim * 4), dtype=np.float32)
                codebooks.append(data.reshape(k, sub_dim))
        return codebooks

    @staticmethod
    def read_pq_codes_in_batches(disk_path: str, batch_size: int = 10000) -> Iterator[np.ndarray]:
        """Read PQ codes from disk in batches.
        
        Args:
            disk_path: Directory path containing vectors.pq
            batch_size: Number of vectors per batch
            
        Yields:
            Batches of PQ codes
        """
        with open(os.path.join(disk_path, 'vectors.pq'), 'rb') as f:
            n_samples, m = struct.unpack('II', f.read(8))
            remaining = n_samples
            
            while remaining > 0:
                current_batch = min(batch_size, remaining)
                data = np.frombuffer(
                    f.read(current_batch * m), 
                    dtype=np.uint8, 
                    count=current_batch * m
                )
                yield data.reshape(current_batch, m)
                remaining -= current_batch

    @staticmethod
    def dequantize_pq_code(pq_code: np.ndarray, codebooks: List[np.ndarray]) -> np.ndarray:
        """Reconstruct vector from PQ code.
        
        Args:
            pq_code: Single PQ code vector of length m
            codebooks: List of codebooks
            
        Returns:
            Reconstructed vector
        """
        m = len(codebooks)
        sub_dim = codebooks[0].shape[1]
        vector = np.empty(m * sub_dim)
        
        for i in range(m):
            vector[i*sub_dim:(i+1)*sub_dim] = codebooks[i][pq_code[i]]
            
        return vector

    @staticmethod
    def compute_distance(query: np.ndarray, candidate: np.ndarray, metric: str = 'l2') -> float:
        """Compute distance between query and candidate vector.
        
        Args:
            query: Query vector
            candidate: Candidate vector
            metric: 'l2' or 'cosine'
            
        Returns:
            Distance between vectors
        """
        if metric == 'l2':
            return np.linalg.norm(query - candidate)
        elif metric == 'cosine':
            return 1 - np.dot(query, candidate) / (np.linalg.norm(query) * np.linalg.norm(candidate))
        else:
            raise ValueError(f"Unknown metric: {metric}")

    @staticmethod
    def search(
        query_vec: np.ndarray, 
        codebooks: List[np.ndarray], 
        disk_path: str, 
        top_k: int = 10,
        metric: str = 'l2',
        batch_size: int = 10000
    ) -> List[Tuple[float, int]]:
        """Search for nearest neighbors.
        
        Args:
            query_vec: Query vector
            codebooks: List of codebooks
            disk_path: Directory containing vectors.pq
            top_k: Number of results to return
            metric: Distance metric ('l2' or 'cosine')
            batch_size: Batch size for reading vectors
            
        Returns:
            List of (distance, index) tuples for top_k results
        """
        heap = []
        
        for batch_idx, pq_batch in enumerate(TinyDiskANN.read_pq_codes_in_batches(disk_path, batch_size)):
            for i, pq_code in enumerate(pq_batch):
                candidate = TinyDiskANN.dequantize_pq_code(pq_code, codebooks)
                dist = TinyDiskANN.compute_distance(query_vec, candidate, metric)
                
                if len(heap) < top_k:
                    heapq.heappush(heap, (-dist, batch_idx * batch_size + i))
                else:
                    heapq.heappushpop(heap, (-dist, batch_idx * batch_size + i))
                    
        return sorted([(-d, idx) for d, idx in heap], key=lambda x: x[0])
