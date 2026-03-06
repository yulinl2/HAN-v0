from __future__ import annotations
import uuid
from typing import Optional

from han.atoms.coder import CoderAtom
from han.atoms.critic import CriticAtom
from han.atoms.planner import PlannerAtom
from han.atoms.retriever import RetrieverAtom
from han.atoms.tester import TesterTool
from han.core.config import HANConfig
from han.core.episode import Episode
from han.core.graph import AtomGraph, DEFAULT_EDGES
from han.core.telemetry import Telemetry
from han.policies.controller import Controller
from han.policies.router import RouterPolicy
from han.policies.scheduler import SchedulerPolicy


def _build_default_atoms(atoms_cfg: dict) -> dict:
    """Construct atom instances from a config dict."""
    from han.atoms.planner import _DEFAULT_PROMPT as _PLANNER_PROMPT
    from han.atoms.critic import _DEFAULT_PROMPT as _CRITIC_PROMPT
    from han.atoms.retriever import _DEFAULT_PROMPT as _RETRIEVER_PROMPT

    planner_cfg = atoms_cfg.get("planner", {})
    coder_cfg = atoms_cfg.get("coder", {})
    critic_cfg = atoms_cfg.get("critic", {})
    retriever_cfg = atoms_cfg.get("retriever", {})

    return {
        "Planner": PlannerAtom(
            model=planner_cfg.get("model", "gpt-4o-mini"),
            system_prompt=planner_cfg.get("system_prompt", _PLANNER_PROMPT),
        ),
        "Coder": CoderAtom(
            model=coder_cfg.get("model", "gpt-4o-mini"),
        ),
        "Critic": CriticAtom(
            model=critic_cfg.get("model", "gpt-4o-mini"),
            system_prompt=critic_cfg.get("system_prompt", _CRITIC_PROMPT),
        ),
        "Retriever": RetrieverAtom(
            model=retriever_cfg.get("model", "gpt-4o-mini"),
            system_prompt=retriever_cfg.get("system_prompt", _RETRIEVER_PROMPT),
        ),
        "Tester": TesterTool(),
    }


class HANOrganism:
    """
    One full HAN agent: atoms + graph + controller + episode runner.

    This is the single top-level handle for "the agent" described in the v1
    blueprint.  It bundles every internal piece and exposes two methods:

        organism.run_episode(task, mode="train"|"eval") -> summary dict
        organism.snapshot() -> JSON-serialisable state dict

    Construction
    ------------
    Use the class-method constructors rather than ``__init__`` directly:

        HANOrganism.from_config(han_config, atoms_cfg)
        HANOrganism.default()          # zero-config, ready to run
    """

    def __init__(
        self,
        config: HANConfig,
        atoms: dict,
        graph: AtomGraph,
        controller: Controller,
        log_dir: str = "logs",
    ):
        self.config = config
        self.atoms = atoms
        self.graph = graph
        self.controller = controller
        self.log_dir = log_dir

        # Cumulative episode counter and reward history (for evolution hooks)
        self._episode_count: int = 0
        self._reward_history: list = []

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_config(
        cls,
        han_config: HANConfig,
        atoms_cfg: Optional[dict] = None,
        edges=None,
        log_dir: str = "logs",
    ) -> "HANOrganism":
        """Build a HANOrganism from parsed config objects."""
        atoms = _build_default_atoms(atoms_cfg or {})
        graph = AtomGraph(edges if edges is not None else DEFAULT_EDGES)
        router = RouterPolicy(candidate_edges=graph.candidate_edges)
        scheduler = SchedulerPolicy(max_steps=han_config.budget.max_steps)
        controller = Controller(router=router, scheduler=scheduler)
        return cls(
            config=han_config,
            atoms=atoms,
            graph=graph,
            controller=controller,
            log_dir=log_dir,
        )

    @classmethod
    def default(cls, log_dir: str = "logs") -> "HANOrganism":
        """Create a ready-to-run organism with default configuration."""
        return cls.from_config(HANConfig(), log_dir=log_dir)

    # ------------------------------------------------------------------
    # Episode interface
    # ------------------------------------------------------------------

    def run_episode(self, task: dict, mode: str = "train") -> dict:
        """
        Run one episode on *task*.

        Parameters
        ----------
        task : dict
            Must contain ``"spec"`` (str) and ``"tests"`` (list[str]).
            Optionally ``"episode_id"`` (str).
        mode : {"train", "eval"}
            In ``"train"`` mode the controller's policies are updated with
            the episode reward at the end.  In ``"eval"`` mode no updates
            are made (policies are frozen).

        Returns
        -------
        dict
            Keys: episode_id, reward, pass_rate, tokens_used, steps,
            final_code.
        """
        episode_id = task.get("episode_id") or uuid.uuid4().hex[:8]
        task_with_id = {**task, "episode_id": episode_id}

        with Telemetry(log_dir=self.log_dir, episode_id=episode_id) as telemetry:
            ep = Episode(
                config=self.config,
                atoms=self.atoms,
                graph=self.graph,
                router=self.controller.router,
                scheduler=self.controller.scheduler,
                telemetry=telemetry,
            )
            result = ep.run(task_with_id)

        self._episode_count += 1
        self._reward_history.append(result["reward"])

        if mode == "train":
            self.controller.update(
                active_edges=self.graph.active_edges,
                reward=result["reward"],
                steps_taken=result["steps"],
                pass_rate=result["pass_rate"],
            )

        return result

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def snapshot(self) -> dict:
        """Return a JSON-serialisable summary of current graph and policies."""
        return {
            "episode_count": self._episode_count,
            "graph": self.graph.to_dict(),
            "controller": self.controller.snapshot(),
            "recent_rewards": self._reward_history[-10:],
        }
