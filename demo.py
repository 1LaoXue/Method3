# demo.py - Demonstration script for CICI-ToM framework
# Shows the pipeline architecture on sample ToM reasoning problems.
# This is a conceptual demo; it does NOT perform real LLM inference.

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cici_tom.pipeline import CICIToMPipeline
from cici_tom.config import CICIConfig
from cici_tom.cici_compute import compute_cici, routing_decision


def demo_simple_case():
    """Demonstrate a low-conflict (first-order belief) instance."""
    config = CICIConfig(cici_threshold=0.45)
    pipeline = CICIToMPipeline(config=config)

    story = (
        "Sally has a ball. She puts it in her basket. "
        "When Sally goes out for a walk, Anne moves the ball "
        "out of the basket and puts it in the box."
    )
    question = "Where will Sally look for the ball?"
    candidates = ["in the basket", "in the box", "under the bed"]

    # Compute CICI (demo: uses synthetic prior)
    prior = pipeline.probe.compute_diagnostic_prior(story, question, candidates)
    cici = compute_cici(prior)
    route = routing_decision(cici, config.cici_threshold)

    print("=" * 60)
    print("DEMO: Simple (low-conflict) case")
    print("=" * 60)
    print(f"Story: {story}")
    print(f"Question: {question}")
    print(f"Candidates: {candidates}")
    print(f"Diagnostic prior: {[f'{p:.3f}' for p in prior]}")
    print(f"CICI value: {cici:.4f}")
    print(f"Routing decision: {route}")
    print()

    result = pipeline.solve(story, question, candidates,
                            correct_answer="in the basket")
    print(f"Path taken: {result['path_taken']}")
    print(f"Final answer: {result.get('final_answer', result.get('answer'))}")
    print(f"CICI value: {result['cici_value']:.4f}")
    if "model_trace" in result:
        print(f"Model expansion trace: {result['model_trace']}")
    print()


def demo_complex_case():
    """Demonstrate a high-conflict (recursive belief) instance."""
    config = CICIConfig(cici_threshold=0.45)
    pipeline = CICIToMPipeline(config=config)

    story = (
        "Emma and David are in the kitchen. Emma puts the milk "
        "in the fridge. David watches her do this. Later, while Emma "
        "is in the garden, David moves the milk to the pantry. Emma "
        "returns to the kitchen but does not open the fridge. David "
        "then tells Emma he moved something, but doesn't say what "
        "or where."
    )
    question = "Where does David think Emma believes the milk is?"
    candidates = ["in the fridge", "in the pantry", "on the counter"]

    # Compute CICI
    prior = pipeline.probe.compute_diagnostic_prior(story, question, candidates)
    cici = compute_cici(prior)
    route = routing_decision(cici, config.cici_threshold)

    print("=" * 60)
    print("DEMO: Complex (high-conflict) case")
    print("=" * 60)
    print(f"Story: {story}")
    print(f"Question: {question}")
    print(f"Candidates: {candidates}")
    print(f"Diagnostic prior: {[f'{p:.3f}' for p in prior]}")
    print(f"CICI value: {cici:.4f}")
    print(f"Routing decision: {route}")
    print()

    result = pipeline.solve(story, question, candidates,
                            correct_answer="in the fridge")
    print(f"Path taken: {result['path_taken']}")
    print(f"Final answer: {result.get('final_answer', result.get('answer'))}")
    print(f"CICI value: {result['cici_value']:.4f}")
    if "scores" in result:
        print(f"Debate scores: {result['scores']}")
    if "answer_matrix" in result:
        print(f"Answer matrix (agents x rounds): {result['answer_matrix']}")
    print()


def demo_configuration():
    """Show available configuration presets."""
    print("=" * 60)
    print("Configuration presets")
    print("=" * 60)

    configs = {
        "default": CICIConfig(),
        "aggressive_debate": CICIConfig(cici_threshold=0.30, debate_rounds=4),
        "conservative": CICIConfig(cici_threshold=0.60, debate_rounds=2),
        "fast_mode": CICIConfig(memory_enabled=False, debate_agents=2),
    }

    for name, cfg in configs.items():
        print(f"\n[{name}]")
        print(f"  cici_threshold={cfg.cici_threshold}")
        print(f"  debate_agents={cfg.debate_agents}, rounds={cfg.debate_rounds}")
        print(f"  memory_enabled={cfg.memory_enabled}")
    print()


if __name__ == "__main__":
    print("CICI-ToM Conceptual Demo")
    print("(This demo uses synthetic data; no LLM calls are made.)")
    print()
    demo_simple_case()
    demo_complex_case()
    demo_configuration()
