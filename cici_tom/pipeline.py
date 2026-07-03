# pipeline.py - Main CICI-ToM orchestration pipeline
# Conceptual demo: ties together all components with CICI-driven routing.

from typing import List, Dict, Optional
from .config import CICIConfig, default_config
from .bayesian_probe import LightweightProbe
from .cici_compute import compute_cici, routing_decision
from .cognitive_deconstruct import CognitiveDeconstructor
from .prune_score_debate import PruneScoreDebate
from .memory_hierarchy import MemoryHierarchy, get_memory


class CICIToMPipeline:
    """
    CICI-ToM: Cognitive Interaction Conflict Index for
    Adaptive Theory of Mind Reasoning.

    The pipeline:
    1. Performs lightweight Bayesian probing to estimate a diagnostic prior.
    2. Computes the Cognitive Interaction Conflict Index (CICI).
    3. Routes instances:
       - Low CICI -> Cognitive Deconstruction (dimension expansion + backtracking)
       - High CICI -> Prune-Score Debate (multi-agent deliberation)
    4. Updates the three-layer memory repository with results.

    This is a conceptual demo of the framework architecture,
    not a production-ready implementation.
    """

    def __init__(self, config: Optional[CICIConfig] = None,
                 llm_backend=None,
                 storage_dir: str = "./memory_store"):
        self.config = config or default_config
        self.llm = llm_backend
        self.probe = LightweightProbe(llm_backend, self.config)
        self.memory = get_memory(storage_dir)
        self.deconstructor = CognitiveDeconstructor(self.probe, self.config,
                                                    self.memory)
        self.debate = PruneScoreDebate(self.config, llm_backend)

    def solve(self, story: str, question: str,
              candidate_answers: List[str],
              correct_answer: Optional[str] = None) -> Dict:
        """
        Main entry point for a single ToM reasoning instance.

        Args:
            story: natural language description of the scenario.
            question: the ToM question to answer.
            candidate_answers: list of answer options.
            correct_answer: ground truth (optional, for memory updates).

        Returns:
            dict with final_answer, path_taken, cici_value, trace, etc.
        """
        # === Step 1: Lightweight Bayesian probing ===
        prior = self.probe.compute_diagnostic_prior(story, question,
                                                    candidate_answers)

        # === Step 2: CICI computation ===
        cici_val = compute_cici(prior, method="competitive_ratio")
        route = routing_decision(cici_val, self.config.cici_threshold)

        # === Step 3: L1 memory retrieval for model initialisation ===
        feature = f"Q:{question[:150]} A:{','.join(candidate_answers)}"
        l1_hits = self.memory.search_l1(feature, top_k=self.config.l1_top_k) \
            if self.config.memory_enabled else []
        initial_model = l1_hits[0].get("structure") if l1_hits else None

        # === Step 4: Route to appropriate reasoning path ===
        if route == "deconstruct":
            result = self._low_conflict_path(story, question, candidate_answers,
                                             initial_model, feature)
        else:
            result = self._high_conflict_path(story, question, candidate_answers,
                                              prior, feature)

        # === Step 5: Memory update ===
        if self.config.memory_enabled:
            success = (result.get("final_answer") == correct_answer
                       if correct_answer else None)
            model_used = initial_model or ["state", "observation", "belief"]
            self.memory.update_l1(feature, model_used,
                                  success if success is not None else True)
            if route == "debate":
                self.memory.store_l3(feature, question,
                                     result.get("final_answer", ""),
                                     result.get("trajectory", {}))

        result["cici_value"] = cici_val
        result["path_taken"] = route
        return result

    def _low_conflict_path(self, story: str, question: str,
                           candidates: List[str],
                           initial_model: Optional[List[str]],
                           feature: str) -> Dict:
        """Cognitive deconstruction path."""
        context = f"Story: {story}"
        result = self.deconstructor.reason(context, question, candidates,
                                           initial_model)
        # Record L2 path
        model_trace = result.get("model_trace", [])
        if len(model_trace) > 1 and self.memory:
            self.memory.record_l2_path(
                model_trace[0], feature, model_trace, success=True)
        return result

    def _high_conflict_path(self, story: str, question: str,
                            candidates: List[str],
                            prior: List[float],
                            feature: str) -> Dict:
        """Prune-score debate path."""
        context = f"Story: {story}\nQuestion: {question}\n"
        context += "Candidates: " + ", ".join(candidates)

        # L3 memory retrieval for relevant debate cases
        l3_cases = None
        if self.memory:
            l3_cases = self.memory.search_l3(feature)

        result = self.debate.conduct_debate(
            question=question, context=context,
            initial_probs=prior, candidate_labels=candidates,
            l3_cases=l3_cases)
        result["trajectory"] = {"answers": result.get("answer_matrix", [])}
        return result


def create_pipeline(llm_model: str = "gpt-4o",
                    storage_dir: str = "./memory_store",
                    **kwargs) -> CICIToMPipeline:
    """Factory function to create a CICI-ToM pipeline instance."""
    config = CICIConfig(llm_model=llm_model, **kwargs)
    return CICIToMPipeline(config=config, storage_dir=storage_dir)
