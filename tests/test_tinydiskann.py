import numpy as np
import os
import tempfile
import shutil
from tinydiskann import TinyDiskANN

def test_end_to_end():
    """Test the full TinyDiskANN workflow."""
    # Create test data
    np.random.seed(42)
    n_samples = 1000
    dim = 64
    data = np.random.randn(n_samples, dim).astype(np.float32)
    
    # Create a temp directory
    temp_dir = tempfile.mkdtemp()
    try:
        # Train codebooks
        codebooks = TinyDiskANN.train_codebooks(data, m=8, k=256)
        
        # Quantize vectors
        pq_codes = TinyDiskANN.quantize_vectors(data, codebooks)
        
        # Store to disk
        TinyDiskANN.store_pq_codes(pq_codes, codebooks, temp_dir)
        
        # Load codebooks
        loaded_codebooks = TinyDiskANN.load_codebooks(temp_dir)
        assert len(loaded_codebooks) == 8
        assert loaded_codebooks[0].shape == (256, 8)  # 64/8=8 dim per subspace
        
        # Test search
        query = np.random.randn(dim)
        results = TinyDiskANN.search(query, loaded_codebooks, temp_dir, top_k=5)
        
        # Verify we get 5 results
        assert len(results) == 5
        assert all(isinstance(r, tuple) and len(r) == 2 for r in results)
        
        # Brute-force verification
        distances = [np.linalg.norm(query - vec) for vec in data]
        true_top_k = np.argsort(distances)[:5]
        
        # Check our top 5 contains at least 1 of the true top 5 (PQ is approximate)
        found = sum(1 for _, idx in results if idx in true_top_k)
        assert found >= 1, f"Only found {found}/5 true nearest neighbors"
        
    finally:
        shutil.rmtree(temp_dir)

def test_pq_reconstruction():
    """Test that PQ codes can reconstruct vectors approximately."""
    np.random.seed(42)
    data = np.random.randn(100, 64).astype(np.float32)
    codebooks = TinyDiskANN.train_codebooks(data, m=8, k=256)
    pq_codes = TinyDiskANN.quantize_vectors(data, codebooks)
    
    # Reconstruct first vector
    reconstructed = TinyDiskANN.dequantize_pq_code(pq_codes[0], codebooks)
    
    # Check reconstruction error is reasonable (using relative error)
    original_norm = np.linalg.norm(data[0])
    error = np.linalg.norm(data[0] - reconstructed)
    relative_error = error / original_norm
    assert relative_error < 0.7, f"Relative reconstruction error too large: {relative_error}"

def test_distance_metrics():
    """Test L2 and cosine distance calculations."""
    a = np.array([1.0, 0.0])
    b = np.array([0.0, 1.0])
    
    # L2 distance between (1,0) and (0,1) should be sqrt(2)
    l2_dist = TinyDiskANN.compute_distance(a, b, 'l2')
    assert np.isclose(l2_dist, np.sqrt(2))
    
    # Cosine distance should be 1 (orthogonal)
    cos_dist = TinyDiskANN.compute_distance(a, b, 'cosine')
    assert np.isclose(cos_dist, 1.0)
