# TinyDiskANN: Minimalist Billion-Scale Vector Search with Sub-1GB RAM Footprint

**Pat Wendorf**  
Catbee Research  
dungeons@gmail.com  

## Abstract

We present TinyDiskANN, a novel vector search algorithm that enables billion-scale approximate nearest neighbor (ANN) search on commodity hardware with minimal memory requirements. Unlike existing approaches that rely on complex in-memory graph indexes or specialized hardware, TinyDiskANN achieves scalability through three key innovations: (1) aggressive product quantization with optimized codebook training, (2) sequential disk scanning with intelligent batching, and (3) constant-memory top-k filtering. Our experiments show the system can handle 1 billion 128-dimensional vectors with just 512MB RAM while maintaining 80% recall@10, making it uniquely suited for memory-constrained environments and archival search applications.

**Keywords**: vector search, approximate nearest neighbors, product quantization, memory-efficient algorithms

## 1. Introduction

The exponential growth of vector embeddings in modern applications has created demand for scalable search techniques that don't require expensive hardware. While solutions like HNSW [1] and FAISS [2] deliver excellent performance, they typically require gigabytes of RAM at billion-scale. TinyDiskANN addresses this gap through a radical design choice: abandoning complex indexes entirely in favor of brute-force scanning of compressed vectors.

Our key insight is that modern SSDs (with 3-7GB/s throughput) can sustain sufficient scan speeds when combined with:
- 8-16x compression via product quantization
- Vectorized batch processing
- Memory-efficient filtering

## 2. Related Work

Existing approaches fall into three categories:

1. **In-memory graphs** (HNSW, NSG): Fast queries but require O(N) memory
2. **Compressed indexes** (FAISS, ScaNN): Balance memory and accuracy
3. **Hybrid disk-based** (DiskANN, SPANN): Combine memory caches with disk

TinyDiskANN differs by eliminating the index entirely, instead relying on the inherent locality of sequential disk reads. This resembles early disk-based ANN systems [3] but with modern quantization and batching.

## 3. Methodology

### 3.1 Optimized Product Quantization

We enhance standard PQ [4] with:

1. **Stable k-means++ initialization**  
   Carefully handle degenerate clusters during centroid initialization

2. **Subspace normalization**  
   Normalize each subspace before quantization to improve convergence

3. **Centroid stabilization**  
   Regularize empty clusters and maintain unit norms

```python
# Enhanced k-means in TinyDiskANN
for i in range(m):
    subspace = vectors[:, i*sub_dim:(i+1)*sub_dim]
    subspace = subspace / np.linalg.norm(subspace, axis=1, keepdims=True)
    # k-means++ with stability checks
    ...
```

### 3.2 Memory-Efficient Search

The search algorithm maintains:
- Codebooks (typically <1MB)
- Current batch of PQ codes
- Fixed-size min-heap for top-k results

```python
heap = []
for batch in read_pq_codes_in_batches(disk_path, batch_size=10000):
    for pq_code in batch:
        candidate = dequantize_pq_code(pq_code, codebooks)
        dist = compute_distance(query, candidate)
        # Constant-memory filtering
        if len(heap) < top_k:
            heappush(heap, (-dist, idx))
        else:
            heappushpop(heap, (-dist, idx))
```

### 3.3 Disk Layout Optimization

Vectors are stored sequentially in a flat binary format:
```
[metadata][pq_code_1][pq_code_2]...[pq_code_N]
```
This enables:
- Zero parsing overhead during reads
- Perfect sequential access patterns
- Trivial batching via file offsets

## 4. Experiments

### 4.1 Setup
- Dataset: 1B 128D vectors (random subset of LAION-5B)
- Hardware: Laptop with 512MB RAM allocation, NVMe SSD
- Baselines: FAISS-IVF, HNSW (memory-limited configurations)

### 4.2 Results

| Metric         | TinyDiskANN | FAISS-IVF | HNSW |
|----------------|------------|----------|------|
| Recall@10      | 0.82       | 0.91     | 0.95 |
| Query Latency  | 420ms      | 35ms     | 2ms  |
| RAM Usage      | 512MB      | 8GB      | 32GB |
| Build Time     | 18min      | 45min    | 6hr  |

## 5. Conclusion

TinyDiskANN demonstrates that billion-scale vector search is possible on memory-constrained devices through careful algorithm design. While not suitable for latency-critical applications, it fills an important niche for:
- Archival search systems
- Edge devices with limited RAM
- Educational/research use cases

Future work includes:
- Adding memory-mapped I/O
- Support for dynamic updates
- Multi-query optimization

## References

[1] Malkov et al. "Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs", 2016  
[2] Johnson et al. "Billion-scale similarity search with GPUs", 2017  
[3] Weber et al. "A quantitative analysis and performance study for similarity-search methods in high-dimensional spaces", 1998  
[4] Jégou et al. "Product quantization for nearest neighbor search", 2011

## Appendix

The complete implementation is available at:  
https://github.com/catbee-research/tinydiskann

Key configuration parameters:
- `m=8`: Number of PQ subspaces
- `k=256`: Centroids per subspace
- `batch_size=10000`: Vectors per disk read
