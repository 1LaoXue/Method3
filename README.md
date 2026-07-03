# CICI-ToM Conceptual Demo

This folder contains a **conceptual demonstration** of the CICI-ToM framework
as described in the submitted manuscript. It is **not** a production implementation
- it shows the architectural skeleton and component interactions without including
the exact algorithmic details, model prompts, or LLM integration code.

## Overview

CICI-ToM (Cognitive Interaction Conflict Index for Adaptive Theory of Mind
Reasoning) dynamically allocates reasoning effort based on posterior cognitive
conflict. Low-conflict instances follow a cognitive deconstruction path;
high-conflict instances trigger a prune-score debate.

## File Structure

```
6-14code/
├── README.md
├── config.py                         # Configuration dataclass
├── demo.py                           # Demo script (synthetic data, no LLM calls)
└── cici_tom/
    ├── __init__.py                   # Package init
    ├── pipeline.py                   # Main orchestration with CICI routing
    ├── cici_compute.py               # CICI computation module
    ├── bayesian_probe.py             # Lightweight Bayesian probing
    ├── cognitive_deconstruct.py      # Low-conflict deconstruction path
    ├── prune_score_debate.py         # High-conflict debate path
    └── memory_hierarchy.py           # Three-layer memory repository
```

## Running the Demo

```bash
cd 6-14code
python demo.py
```

The demo runs with synthetic placeholder data and makes **no LLM API calls**.
It illustrates the pipeline flow: prior estimation -> CICI computation ->
routing -> deconstruction or debate -> memory update.

## Privacy and Intellectual Property

This code is a **conceptual sketch** provided for reviewers. The exact
implementation details (model prompts, likelihood estimation algorithms,
specific hyperparameter schedules, and full debate protocols) are omitted
to protect the intellectual property of the submitted work.
