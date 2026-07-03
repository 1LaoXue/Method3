# config.py - Configuration parameters for CICI-ToM framework (conceptual demo)

from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class CICIConfig:
    """Global configuration for the CICI-ToM pipeline."""

    # --- CICI Routing ---
    cici_threshold: float = 0.45          # tau: above this, route to prune-score debate
    prior_weight: float = 0.3             # weight of diagnostic prior in CICI computation

    # --- Cognitive Deconstruction ---
    utility_tradeoff: float = 0.15        # alpha: model complexity penalty
    window_stop_epsilon: float = 0.01     # epsilon: minimal utility improvement for backtracking
    max_backtrack_steps: int = 5          # maximum time window expansion steps

    # --- Prune-Score Debate ---
    debate_agents: int = 3                # N: number of debate agents
    debate_rounds: int = 3                # R: number of debate rounds
    # scoring weights: (w_init, w_shift, w_stay, w_drop)
    scoring_weights: Tuple[float, ...] = (20.0, 25.0, 30.0, 20.0)
    strict_pruning: bool = False           # if True, only YES-labeled responses survive pruning

    # --- Memory ---
    memory_enabled: bool = True
    l1_top_k: int = 3                     # top-k prototypes for L1 retrieval
    l2_similarity_threshold: float = 0.85 # threshold for L2 memory hit
    l3_similarity_threshold: float = 0.85 # threshold for L3 debate case retrieval
    memory_decay_factor: float = 0.95      # time-based decay for memory entries
    memory_decay_days: float = 7.0         # days after which decay begins

    # --- Backend ---
    llm_model: str = "gpt-4o"
    temperature: float = 0.0
    seed: int = 42

    # --- Candidate mental dimensions ---
    candidate_dimensions: List[str] = field(default_factory=lambda: [
        "belief", "goal", "emotion", "intention", "knowledge"
    ])


# Default configuration instance
default_config = CICIConfig()
