# cognitive_deconstruct.py - Low-conflict reasoning path
# Conceptual demo: dimension expansion + time-window backtracking
# Architecture shown, not the exact production algorithm.

import math
from typing import List, Dict, Optional, Tuple, Any
from .bayesian_probe import LightweightProbe
from .memory_hierarchy import MemoryHierarchy, get_memory


class CognitiveDeconstructor:
    """
    Cognitive deconstruction path for low-CICI instances.

    Two complementary operations:
    1. Cognitive Dimension Expansion - progressively adds mental variables
       (belief, goal, emotion, etc.) to the inference model when the current
       model cannot yield a confident judgment.
    2. Time Window Backtracking - expands the observation window backwards
       to incorporate earlier evidence when current window is insufficient.
    """

    def __init__(self, probe: LightweightProbe, config: Any,
                 memory: Optional[MemoryHierarchy] = None):
        self.probe = probe
        self.config = config
        self.memory = memory or get_memory()

    def reason(self, context: str, question: str,
               candidate_answers: List[str],
               initial_model: Optional[List[str]] = None) -> Dict:
        """
        Execute the cognitive deconstruction reasoning path.

        Returns a dict with:
            - answer: selected answer
            - confidence: posterior confidence
            - model_trace: the sequence of model expansions
            - utility_trace: utility values at each step
        """
        alpha = getattr(self.config, "utility_tradeoff", 0.15)
        epsilon = getattr(self.config, "window_stop_epsilon", 0.01)
        max_backtrack = getattr(self.config, "max_backtrack_steps", 5)

        # Initialise model
        current_model = initial_model or ["state", "observation", "belief"]
        model_trace = [list(current_model)]
        utility_trace = []

        # Compute initial posterior and utility
        posterior = self._evaluate_model(current_model, context, question,
                                         candidate_answers)
        current_utility = self._compute_utility(posterior, len(current_model),
                                                alpha)
        utility_trace.append(current_utility)

        # ---- Phase 1: Cognitive Dimension Expansion ----
        candidate_dims = getattr(self.config, "candidate_dimensions", [])
        for dim in candidate_dims:
            if dim in current_model:
                continue

            # Query L2 memory for historical utility of this dimension
            l2_hint = None
            if self.memory:
                l2_hint = self.memory.search_l2(current_model, context[:200])

            # Evaluate marginal gain of adding this dimension
            expanded = list(set(current_model + [dim]))
            new_posterior = self._evaluate_model(expanded, context, question,
                                                 candidate_answers)
            new_utility = self._compute_utility(new_posterior, len(expanded),
                                                alpha)
            delta = new_utility - current_utility

            if self.memory:
                self.memory.record_l2_utility(current_model, context[:200],
                                              dim, delta)

            if delta > 0:
                current_model = expanded
                posterior = new_posterior
                current_utility = new_utility
                model_trace.append(list(current_model))
                utility_trace.append(current_utility)

        # ---- Phase 2: Time Window Backtracking ----
        window_start = 0  # in full implementation, derived from timeline
        for step in range(max_backtrack):
            if window_start <= 0:
                break
            window_start -= 1
            # In production: re-run inference with expanded window
            new_posterior = self._evaluate_model(current_model, context,
                                                 question, candidate_answers,
                                                 window_offset=-step - 1)
            new_utility = self._compute_utility(new_posterior,
                                                len(current_model), alpha)
            delta = new_utility - current_utility
            if delta < epsilon:
                break
            posterior = new_posterior
            current_utility = new_utility

        # ---- Final answer selection ----
        best_answer = max(posterior, key=posterior.get)
        top_prob = posterior[best_answer]

        return {
            "answer": best_answer,
            "confidence": top_prob,
            "model_trace": model_trace,
            "utility_trace": utility_trace,
            "posterior": posterior,
        }

    def _evaluate_model(self, model_vars: List[str], context: str,
                        question: str, candidates: List[str],
                        window_offset: int = 0) -> Dict[str, float]:
        """Run inference with the given model variables."""
        # Build hypotheses for each variable in the model
        hypotheses = {}
        for var in model_vars:
            if var in ("state", "observation"):
                hypotheses[var] = ["observed"]
            else:
                # In production, LLM proposes hypotheses
                hypotheses[var] = candidates

        observations = {"context": context, "question": question}
        return self.probe.compute_posterior(observations, hypotheses,
                                            model_vars[-1])

    def _compute_utility(self, posterior: Dict[str, float],
                         model_size: int, alpha: float) -> float:
        """Utility = -H(posterior) - alpha * |model|."""
        probs = list(posterior.values())
        entropy = -sum(p * math.log(p + 1e-10) for p in probs if p > 0)
        return -entropy - alpha * model_size
