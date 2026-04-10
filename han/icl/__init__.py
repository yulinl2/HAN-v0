"""HAN ICL — In-Context Learning based Hierarchical Agentic Network.

This module implements HAN's orchestration layer using prompt engineering
and in-context learning rather than RL-trained policies. The frozen atomic
LLMs coordinate through an ICL orchestrator that reads the full trajectory
and decides routing/scheduling via chain-of-thought reasoning.
"""

from han.icl.backend import LLMBackend, OpenAIBackend, AnthropicBackend, MockBackend
from han.icl.atoms import PlannerAtom, CoderAtom, CriticAtom, RetrieverAtom, TesterAtom
from han.icl.orchestrator import ICLOrchestrator
from han.icl.episode import ICLEpisode
from han.icl.organism import ICLOrganism
from han.icl.trajectory import Trajectory, TrajectoryStep

__all__ = [
    "LLMBackend", "OpenAIBackend", "AnthropicBackend", "MockBackend",
    "PlannerAtom", "CoderAtom", "CriticAtom", "RetrieverAtom", "TesterAtom",
    "ICLOrchestrator", "ICLEpisode", "ICLOrganism",
    "Trajectory", "TrajectoryStep",
]
