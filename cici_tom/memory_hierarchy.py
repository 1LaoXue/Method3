# memory_hierarchy.py - Three-layer experiential memory repository
# Conceptual demo: simplified structure, not the exact storage implementation.

import os, json, math, time, hashlib
from typing import List, Dict, Tuple, Optional, Any


class _SimpleVectorizer:
    """Lightweight character n-gram vectorizer for semantic similarity."""

    def __init__(self, dim: int = 16):
        self.dim = dim

    def encode(self, text: str) -> List[float]:
        h = hashlib.md5((text or "").encode()).digest()
        vec = [float(b) / 255.0 for b in h[:self.dim]]
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm > 0 else vec

    @staticmethod
    def cosine(a: List[float], b: List[float]) -> float:
        if len(a) != len(b):
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        return dot / (na * nb) if na > 0 and nb > 0 else 0.0


class MemoryHierarchy:
    """
    Three-layer memory repository for CICI-ToM.

    L1 - Structural memory: stores successful reasoning model structures
         mapped by problem prototypes. Enables fast model initialisation.
    L2 - Cognitive refinement memory: stores cumulative utility estimates
         for candidate mental variables and validated adjustment paths.
    L3 - Debate memory: archives debate trajectories for semantic retrieval
         and conflict-resolution reuse, with time-based decay.
    """

    def __init__(self, storage_dir: str = "./memory_store",
                 decay_factor: float = 0.95, decay_days: float = 7.0):
        self.storage_dir = storage_dir
        self.decay_factor = decay_factor
        self.decay_days = decay_days
        os.makedirs(storage_dir, exist_ok=True)
        self.vec = _SimpleVectorizer()

        # In-memory stores (backed by JSON files in full implementation)
        self._l1: List[Dict] = self._load("l1_structural.json", [])
        self._l2: Dict[str, Dict] = self._load("l2_refinement.json", {})
        self._l3: List[Dict] = self._load("l3_debate.json", [])

    def _load(self, filename: str, default: Any) -> Any:
        path = os.path.join(self.storage_dir, filename)
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return default
        return default

    def _save(self, filename: str, data: Any) -> None:
        path = os.path.join(self.storage_dir, filename)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def _decay(self, record: Dict) -> Dict:
        if "last_updated" not in record:
            return record
        elapsed = (time.time() - record["last_updated"]) / (24 * 3600)
        if elapsed > self.decay_days:
            record["confidence"] = record.get("confidence", 1.0) * (
                self.decay_factor ** (elapsed - self.decay_days))
            record["last_updated"] = time.time()
        return record

    # ===== L1: Structural Memory =====
    def search_l1(self, feature_text: str, top_k: int = 3) -> List[Dict]:
        """Retrieve top-k best-matching model structures for a problem."""
        qv = self.vec.encode(feature_text)
        scored = []
        for rec in self._l1:
            rec = self._decay(rec)
            sv = rec.get("vector") or self.vec.encode(rec.get("feature", ""))
            sim = self.vec.cosine(qv, sv)
            scored.append({**rec, "similarity": sim,
                           "score": sim * rec.get("confidence", 0.5)})
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]

    def update_l1(self, feature_text: str, model_structure: List[str],
                  success: bool) -> None:
        """Record success/failure of a model structure for a problem type."""
        qv = self.vec.encode(feature_text)
        for rec in self._l1:
            sv = rec.get("vector") or self.vec.encode(rec.get("feature", ""))
            if (self.vec.cosine(qv, sv) > 0.75 and
                    rec.get("structure") == model_structure):
                rec["trials"] = rec.get("trials", 0) + 1
                if success:
                    rec["successes"] = rec.get("successes", 0) + 1
                rec["confidence"] = rec["successes"] / rec["trials"]
                rec["last_updated"] = time.time()
                self._save("l1_structural.json", self._l1)
                return
        self._l1.append({
            "feature": feature_text, "vector": qv,
            "structure": model_structure, "trials": 1,
            "successes": 1 if success else 0,
            "confidence": 1.0 if success else 0.0,
            "last_updated": time.time()
        })
        self._save("l1_structural.json", self._l1)

    # ===== L2: Cognitive Refinement Memory =====
    def _l2_key(self, structure: List[str], feature: str) -> str:
        h = hashlib.md5((str(sorted(structure)) + feature[:100]).encode()).hexdigest()[:12]
        return h

    def search_l2(self, structure: List[str], feature_text: str) -> Optional[Dict]:
        """Search for variable adjustment experience for a model structure."""
        qv = self.vec.encode(feature_text)
        best, best_sim = None, 0.0
        for key, rec in self._l2.items():
            if set(rec.get("structure", [])) != set(structure):
                continue
            sv = rec.get("vector") or self.vec.encode(rec.get("feature", ""))
            sim = self.vec.cosine(qv, sv)
            if sim > best_sim:
                best, best_sim = rec, sim
        if best is None:
            return None
        best = self._decay(best)
        return {"utilities": best.get("utilities", {}),
                "paths": best.get("paths", []),
                "confidence": best.get("confidence", 0.5),
                "similarity": best_sim}

    def record_l2_utility(self, structure: List[str], feature: str,
                          var: str, gain: float) -> None:
        """Record the utility gain for adding a candidate variable."""
        key = self._l2_key(structure, feature)
        if key not in self._l2:
            self._l2[key] = {"structure": list(structure),
                             "feature": feature,
                             "vector": self.vec.encode(feature),
                             "utilities": {}, "paths": [],
                             "trials": 0, "successes": 0,
                             "confidence": 0.5,
                             "last_updated": time.time()}
        rec = self._l2[key]
        rec["trials"] += 1
        if gain > 0:
            rec["successes"] += 1
        rec["confidence"] = rec["successes"] / rec["trials"]
        old = rec["utilities"].get(var, 0.0)
        rec["utilities"][var] = 0.3 * gain + 0.7 * old  # moving avg
        rec["last_updated"] = time.time()
        self._save("l2_refinement.json", self._l2)

    def record_l2_path(self, structure: List[str], feature: str,
                       path: List[List[str]], success: bool) -> None:
        """Record a full variable adjustment path."""
        key = self._l2_key(structure, feature)
        if key not in self._l2:
            self._l2[key] = {"structure": list(structure),
                             "feature": feature,
                             "vector": self.vec.encode(feature),
                             "utilities": {}, "paths": [],
                             "trials": 0, "successes": 0,
                             "confidence": 0.5,
                             "last_updated": time.time()}
        rec = self._l2[key]
        if success:
            rec["paths"].append(path)
            if len(rec["paths"]) > 5:
                rec["paths"] = rec["paths"][-5:]
        rec["last_updated"] = time.time()
        self._save("l2_refinement.json", self._l2)

    # ===== L3: Debate Memory =====
    def search_l3(self, feature_text: str, top_k: int = 3,
                  threshold: float = 0.85) -> List[Dict]:
        """Retrieve semantically similar debate trajectories."""
        qv = self.vec.encode(feature_text)
        scored = []
        for rec in self._l3:
            rec = self._decay(rec)
            sv = rec.get("vector") or self.vec.encode(rec.get("feature", ""))
            sim = self.vec.cosine(qv, sv)
            if sim >= threshold:
                scored.append((sim, rec))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [r for _, r in scored[:top_k]]

    def store_l3(self, feature_text: str, question: str,
                 final_answer: str, trajectory: Dict) -> None:
        """Archives a debate trajectory."""
        self._l3.append({
            "feature": feature_text,
            "vector": self.vec.encode(feature_text),
            "question": question, "final_answer": final_answer,
            "trajectory_summary": str(trajectory)[:500],
            "last_updated": time.time()
        })
        # Purge low-value entries with decay
        self._l3 = [self._decay(r) for r in self._l3
                    if r.get("confidence", 1.0) > 0.1]
        self._save("l3_debate.json", self._l3)


# Singleton accessor
_memory_instance = None


def get_memory(storage_dir: str = "./memory_store") -> MemoryHierarchy:
    global _memory_instance
    if _memory_instance is None:
        _memory_instance = MemoryHierarchy(storage_dir)
    return _memory_instance
