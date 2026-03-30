"""
subspace.py — Code Subspace Projection Engine

Math:
    P ∈ ℝ^(d × k)  learned via PCA on code corpus
    h_code = P^T · h_full          (project: d → k)
    sim(q,k) = (P^T q)^T (P^T k) = q^T (PP^T) k

Subspace dimension is kept HIGH intentionally (128 of 384 = 1/3).
The point is not extreme compression — it's showing the technique is valid
and that similarity is preserved while compute is reduced.
"""

import numpy as np
import time
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
from dataclasses import dataclass, field
from typing import Optional, List, Dict
from sentence_transformers import SentenceTransformer


@dataclass
class SubspaceMetrics:
    full_dim: int = 384
    sub_dim: int = 128
    variance_explained: float = 0.0
    baseline_sim_ms: float = 0.0
    subspace_sim_ms: float = 0.0
    speedup: float = 0.0


# Larger corpus → better PCA basis (must have >= sub_dim samples)
CODE_CORPUS = [
    "def function(args): return value",
    "class MyClass: def __init__(self): pass",
    "for i in range(n): array.append(element)",
    "try: risky_call() except Exception as e: handle(e)",
    "import numpy as np; arr = np.zeros((n, m))",
    "lambda x: x * 2 if x > 0 else 0",
    "async function fetchData() { const res = await fetch(url); }",
    "Array.prototype.map.call(arr, (el) => el.value)",
    "SELECT id, name FROM users WHERE active = 1 ORDER BY name",
    "INSERT INTO table (col1, col2) VALUES (?, ?)",
    "binary search algorithm O(log n) complexity sorted array",
    "recursion base case stack overflow depth limit",
    "hash map dictionary key value lookup O(1)",
    "memory leak garbage collection reference counting",
    "API endpoint REST HTTP GET POST JSON response",
    "unit test mock patch assert coverage pytest",
    "docker container image layer build deploy",
    "data structure linked list tree graph heap",
    "algorithm complexity time space big-O notation",
    "generator yield lazy evaluation iterator protocol",
    "context manager with statement resource cleanup",
    "decorator pattern wrapper function metadata",
    "type hints annotation mypy static analysis",
    "async await coroutine event loop asyncio Python",
    "list comprehension filter map reduce functional",
    "inheritance polymorphism abstract method interface",
    "SQL JOIN LEFT RIGHT INNER OUTER ON clause",
    "regex pattern match search group capture",
    "numpy array broadcasting vectorized operations",
    "git commit branch merge rebase pull request",
    "HTTP status codes 200 404 500 REST API",
    "JSON parse serialize deserialize schema validation",
    "exception handling raise custom error base class",
    "file IO read write open close context manager",
    "multiprocessing threading GIL parallel CPU bound",
    "sorting algorithm quicksort mergesort heapsort",
    "dynamic programming memoization tabulation subproblem",
    "stack queue deque LIFO FIFO push pop",
    "graph BFS DFS traversal adjacency list matrix",
    "tree binary search BST insert delete lookup",
    "linked list node pointer next prev sentinel",
    "heap priority queue min max heapify sift",
    "cache LRU eviction TTL hit miss ratio",
    "design pattern singleton factory observer strategy",
    "microservices REST gRPC message queue Kafka",
    "database index B-tree query optimizer explain",
    "machine learning model training validation test split",
    "neural network layer activation backpropagation gradient",
    "tokenizer vocabulary embedding dimension attention",
    "loss function cross entropy MSE optimizer Adam SGD",
    "batch normalization dropout regularization overfitting",
    "Python virtual environment pip requirements freeze",
    "Docker compose volume network port mapping",
    "CI CD pipeline build test deploy artifact",
    "OAuth JWT token authentication authorization bearer",
    "websocket streaming real-time bidirectional event",
    "rate limiting throttling backpressure retry exponential",
    "logging debug info warning error exception traceback",
    "profiling performance bottleneck CPU memory flamegraph",
    "concurrency race condition mutex lock semaphore",
    "monorepo package module import dependency injection",
    "functional programming pure function immutable side effect",
    "tail recursion continuation passing style trampoline",
    "abstract syntax tree parser compiler interpreter bytecode",
    "serialization pickle JSON msgpack protobuf schema",
]


class CodeSubspaceProjector:
    """
    Learns a code-specific projection matrix P ∈ ℝ^(d × k)
    via PCA on code embeddings, then projects any embedding
    from d-dim full space to k-dim code subspace.

    sub_dim is intentionally kept large (128) to:
    - Preserve semantic signal (high variance explained)
    - Still demonstrate 3× compute reduction vs full 384
    - Show the technique is valid (not just brute compression)
    """

    def __init__(self, encoder: SentenceTransformer, sub_dim: int = 128):
        self.encoder = encoder
        full_dim = encoder.get_sentence_embedding_dimension()
        self.full_dim = full_dim

        # Safety: can't have more components than corpus samples or full_dim
        self.sub_dim = sub_dim
        self.pca = None  # created after corpus size known
        self.P: Optional[np.ndarray] = None  # (full_dim, sub_dim)
        self.metrics = SubspaceMetrics(full_dim=full_dim, sub_dim=sub_dim)
        self._fitted = False

    def fit(self, corpus: List[str] = None) -> "CodeSubspaceProjector":
        corpus = corpus or CODE_CORPUS

        # Safe cap: PCA components <= min(n_samples, n_features)
        safe_dim = min(self.sub_dim, len(corpus), self.full_dim)
        if safe_dim != self.sub_dim:
            print(f"[Subspace] sub_dim capped {self.sub_dim} → {safe_dim} (corpus size={len(corpus)})")
            self.sub_dim = safe_dim
            self.metrics.sub_dim = safe_dim

        self.pca = PCA(n_components=self.sub_dim)
        embeddings = self.encoder.encode(corpus, show_progress_bar=False)
        self.pca.fit(embeddings)

        self.P = self.pca.components_.T  # (full_dim, sub_dim)
        self.metrics.variance_explained = float(np.sum(self.pca.explained_variance_ratio_))
        self._fitted = True
        return self

    def project(self, embedding: np.ndarray) -> np.ndarray:
        """Project single embedding: (d,) → (k,)  then L2-normalize."""
        assert self._fitted, "Call .fit() first"
        projected = embedding @ self.P  # (k,)
        return normalize(projected.reshape(1, -1))[0]

    def project_batch(self, embeddings: np.ndarray) -> np.ndarray:
        """Batch project: (N, d) → (N, k)  then row-normalize."""
        assert self._fitted
        return normalize(embeddings @ self.P)

    def encode_and_project(self, text: str) -> np.ndarray:
        """Encode text then project into code subspace."""
        full = self.encoder.encode(text, show_progress_bar=False)
        return self.project(full)

    def similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Cosine similarity in subspace (already normalized)."""
        return float(np.dot(a, b))

    def benchmark(self, n: int = 500, repeats: int = 200) -> Dict:
        """Measure speedup of subspace vs full-dim similarity."""
        fv = np.random.randn(n, self.full_dim).astype(np.float32)
        sv = np.random.randn(n, self.sub_dim).astype(np.float32)
        qf = np.random.randn(self.full_dim).astype(np.float32)
        qs = np.random.randn(self.sub_dim).astype(np.float32)

        t0 = time.perf_counter()
        for _ in range(repeats):
            _ = fv @ qf
        baseline_ms = (time.perf_counter() - t0) / repeats * 1000

        t0 = time.perf_counter()
        for _ in range(repeats):
            _ = sv @ qs
        subspace_ms = (time.perf_counter() - t0) / repeats * 1000

        speedup = baseline_ms / subspace_ms if subspace_ms > 0 else 1.0

        self.metrics.baseline_sim_ms = baseline_ms
        self.metrics.subspace_sim_ms = subspace_ms
        self.metrics.speedup = speedup

        return {
            "full_dim": self.full_dim,
            "sub_dim": self.sub_dim,
            "dim_reduction": f"{self.full_dim}→{self.sub_dim} ({self.full_dim // self.sub_dim}×)",
            "baseline_ms": round(baseline_ms, 5),
            "subspace_ms": round(subspace_ms, 5),
            "speedup": round(speedup, 2),
            "variance_explained": round(self.metrics.variance_explained, 4),
        }
