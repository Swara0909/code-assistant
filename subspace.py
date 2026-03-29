"""
core/subspace.py — Code Subspace Projection Engine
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
]


class CodeSubspaceProjector:
    """
    Learns a code-specific projection matrix P ∈ ℝ^(d × k)
    via PCA on code embeddings, then projects any embedding
    from d-dim full space to k-dim code subspace.

    Math:
        h_code = P^T · h_full     (project: d → k)
        sim(q,k) = (P^T q)^T (P^T k) = q^T (PP^T) k

    Dimension reduction: d/k = 384/128 ≈ 3x
    """

    def __init__(self, encoder: SentenceTransformer, sub_dim: int = 128):
        self.encoder = encoder
        full_dim = encoder.get_sentence_embedding_dimension()
        self.full_dim = full_dim
        self.sub_dim = sub_dim
        self.pca = PCA(n_components=sub_dim)
        self.P: Optional[np.ndarray] = None  # (full_dim, sub_dim)
        self.metrics = SubspaceMetrics(full_dim=full_dim, sub_dim=sub_dim)
        self._fitted = False

    def fit(self, corpus: List[str] = None) -> "CodeSubspaceProjector":
        corpus = corpus or CODE_CORPUS
        embeddings = self.encoder.encode(corpus, show_progress_bar=False)
        self.pca.fit(embeddings)
        self.P = self.pca.components_.T  # (full_dim, sub_dim)
        self.metrics.variance_explained = float(np.sum(self.pca.explained_variance_ratio_))
        self._fitted = True
        return self

    def project(self, embedding: np.ndarray) -> np.ndarray:
        """Project single embedding: (d,) → (k,)"""
        assert self._fitted, "Call .fit() first"
        projected = embedding @ self.P  # (k,)
        return normalize(projected.reshape(1, -1))[0]

    def project_batch(self, embeddings: np.ndarray) -> np.ndarray:
        """Batch project: (N, d) → (N, k)"""
        assert self._fitted
        return normalize(embeddings @ self.P)

    def encode_and_project(self, text: str) -> np.ndarray:
        """Encode text then project into code subspace."""
        full = self.encoder.encode(text, show_progress_bar=False)
        return self.project(full)

    def benchmark(self, n: int = 500, repeats: int = 100) -> Dict:
        """Measure speedup of subspace vs full-dim similarity."""
        fv = np.random.randn(n, self.full_dim).astype(np.float32)
        sv = np.random.randn(n, self.sub_dim).astype(np.float32)
        qf = np.random.randn(self.full_dim).astype(np.float32)
        qs = np.random.randn(self.sub_dim).astype(np.float32)

        t0 = time.perf_counter()
        for _ in range(repeats): fv @ qf
        baseline_ms = (time.perf_counter() - t0) / repeats * 1000

        t0 = time.perf_counter()
        for _ in range(repeats): sv @ qs
        subspace_ms = (time.perf_counter() - t0) / repeats * 1000

        speedup = baseline_ms / subspace_ms
        self.metrics.baseline_sim_ms = baseline_ms
        self.metrics.subspace_sim_ms = subspace_ms
        self.metrics.speedup = speedup

        return {
            "full_dim": self.full_dim,
            "sub_dim": self.sub_dim,
            "dim_reduction": round(self.full_dim / self.sub_dim, 1),
            "baseline_ms": round(baseline_ms, 5),
            "subspace_ms": round(subspace_ms, 5),
            "speedup": round(speedup, 2),
            "variance_explained": round(self.metrics.variance_explained, 4),
        }