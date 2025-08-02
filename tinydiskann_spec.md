## **Library Name**

`TinyDiskANN`

## **High-Level Design**

- **Storage**: All vectors are compressed (quantized) and stored sequentially on disk (e.g., SSD, HDD).
- **Quantization**: Product Quantization (PQ) or 4-bit uniform quantization is used to reduce storage footprint.
- **Retrieval**: Given a query vector, read vectors one by one (or batch by batch) from disk, dequantize, compute distance (e.g., cosine or L2), and keep the top k candidates.
- **Memory Use**: Only the query, a single (or a small batch) of vectors, PQ codebooks, and current top k results reside in RAM at any time.


## **Core Components**

### 1. Quantization

- **Product Quantization**: Split the original vector $x \in \mathbb{R}^d$ into $m$ sub-vectors, each quantized by a codebook of $k$ centroids.
    - For each sub-vector: $c_i = \arg\min_{c\in Codebook_i} \|x_i - c\|^2$
    - Store code indices $(c_1, ..., c_m)$ instead of original values.

**Quantization formula:**

$$
x \rightarrow \text{PQ-codes: } (c_1, \ldots, c_m)
$$

- **Dequantization**:

$$
\tilde{x} = [Codebook_1[c_1], \ldots, Codebook_m[c_m]]
$$

### 2. Disk Data Structure

- **Data file**: Sequential binary file of all PQ codes for vectors (`vectors.pq`).
- **Codebook file**: Stores the codebooks used for dequantization (`codebooks.bin`).
- **Metadata**: Number of vectors, PQ configuration, dimension, etc.


### 3. API Specification (Key Functions)

#### Ingest/Quantize

```python
def train_codebooks(vectors, m, k):
    # Train PQ codebooks from sample of the vectors
    # Returns codebooks: list of ndarray (one per subspace)
    pass

def quantize_vectors(vectors, codebooks):
    # For each vector, split and quantize using codebooks
    # Return List[List[int]] (PQ codes)
    pass

def store_pq_codes(pq_codes, codebooks, disk_path):
    # Write PQ codes and codebooks to disk
    pass
```


#### Query/Search

```python
def load_codebooks(disk_path):
    # Loads codebooks from disk into memory
    pass

def read_pq_codes_in_batches(disk_path, batch_size):
    # Yields batched PQ codes from disk
    pass

def dequantize_pq_code(pq_code, codebooks):
    # Reconstructs vector from PQ codes using codebooks
    pass

def compute_distance(query, candidate, metric='l2'):
    # Returns L2 or cosine distance
    pass

def search(query_vec, codebooks, vector_file_path, top_k):
    queue = min_heap_of_size(top_k)
    for pq_batch in read_pq_codes_in_batches(vector_file_path, batch_size=10000):
        for pq_code in pq_batch:
            candidate = dequantize_pq_code(pq_code, codebooks)
            dist = compute_distance(query_vec, candidate)
            queue.add_if_closer(dist, pq_code)
    return queue.get_results()
```


### 4. **Pseudo-code: End-to-End ANN Search**

```python
# Train fixed codebooks (single time cost)
codebooks = train_codebooks(sample_vectors, m=8, k=16)

# Quantize all vectors and persist to disk
pq_codes = quantize_vectors(all_vectors, codebooks)
store_pq_codes(pq_codes, codebooks, disk_path)

# Search
codebooks = load_codebooks(disk_path)
results = search(query_vector, codebooks, 'vectors.pq', top_k=10)
```


### 5. **Mathematical Formulas**

- **Product quantization for sub-vector $x^{(i)}$:**

$$
c_i = \underset{j=1,\ldots,k}{\arg\min} \|x^{(i)} - c_j^{(i)}\|^2
$$
- **Reconstruction:**

$$
\tilde{x} = [c_1^{(1)}, c_2^{(2)}, ..., c_m^{(m)}]
$$
- **L2 Distance (can be replaced by cosine):**

$$
\mathrm{dist}(q, x) = \sqrt{\sum_{l=1}^{d}(q_l - x_l)^2}
$$
---

### 6. **Disk and RAM Management**

- Read sequentially from disk to minimize seeks (max throughput on HDD/SD).
- Batch processing (e.g., process 10,000 vectors per read) to reduce syscalls.
- RAM stays minimal: codebooks (<1MB typically), a few batched vectors, and a small heap for top-k results.


### 7. **Optimization Notes**

- PQ batch dequantization can be vectorized even for CPUs, within memory limits.
- You can tune PQ (fewer bits = more compression but worse recall).
- To further reduce disk IO, you can lazily scan only part of the dataset for “very approximate” queries.


## **Conclusion**

- No graph or tree index; just a sequential disk scan on compressed PQ codes.
- RAM limited to codebooks, the query vector, a shrinkable buffer for the current top k best matches, and working batch.
- Easily fits sub-4GB RAM—even with billions of vectors—at the cost of high query latency.
- Extremely portable: just Python/C/Rust with file IO and no GPU dependencies.

This is a proven and practical approach for memory-constrained billion-scale retrieval where high latency is acceptable.

