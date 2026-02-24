from __future__ import annotations
from typing import Dict, List, Optional

from han.core.config import HANConfig
from han.core.graph import AtomGraph
from han.core.messages import make_message
from han.core.reward import compute_reward
from han.core.telemetry import Telemetry


class Episode:
    def __init__(
        self,
        config: HANConfig,
        atoms: dict,
        graph: AtomGraph,
        router,
        scheduler,
        telemetry: Optional[Telemetry] = None,
    ):
        self.config = config
        self.atoms = atoms
        self.graph = graph
        self.router = router
        self.scheduler = scheduler
        self.telemetry = telemetry

    def run(self, task: dict) -> dict:
        spec = task.get("spec", "")
        tests = task.get("tests", [])
        episode_id = task.get("episode_id", "")

        # Inbox: node_name -> list of Messages
        inbox: Dict[str, List] = {node: [] for node in self.graph.nodes}

        # Bootstrap: send spec to SpecCompressor or Planner
        start_node = "SpecCompressor" if "SpecCompressor" in self.atoms else "Planner"
        bootstrap_msg = make_message(
            from_node="__env__",
            to_node=start_node,
            intent="bootstrap",
            summary=spec,
            episode_id=episode_id,
            step=0,
        )
        inbox.setdefault(start_node, []).append(bootstrap_msg)

        tokens_used = 0
        steps_run = 0
        final_code = ""

        for step in range(1, self.config.budget.max_steps + 1):
            next_node, stop_flag = self.scheduler(self.graph, inbox, step)

            if stop_flag:
                break
            if next_node is None or not inbox.get(next_node):
                break

            atom = self.atoms.get(next_node)
            if atom is None:
                inbox[next_node] = []
                continue

            messages = inbox.pop(next_node, [])
            output = atom(messages, step=step)

            # Track tokens and final code
            tokens_used += getattr(output, "cost_est", 0)
            if next_node == "Coder":
                final_code = output.summary

            # Log telemetry
            if self.telemetry:
                self.telemetry.log({
                    "step": step,
                    "node": next_node,
                    "intent": output.intent,
                    "cost_est": output.cost_est,
                    "certainty": output.certainty,
                })

            # Route output to target nodes
            targets = self.router(self.graph, output)
            for target in targets:
                msg = make_message(
                    from_node=next_node,
                    to_node=target,
                    intent=output.intent,
                    summary=output.summary,
                    certainty=output.certainty,
                    novelty_est=output.novelty_est,
                    cost_est=0,
                    evidence=list(output.evidence),
                    diff_hint=output.diff_hint,
                    episode_id=episode_id,
                    step=step,
                    parents=[output.id],
                )
                inbox.setdefault(target, []).append(msg)

            steps_run = step

        # Run tester on final code
        pass_rate = 0.0
        tester = self.atoms.get("Tester")
        if tester and final_code:
            tester_msg = make_message(
                from_node="__env__",
                to_node="Tester",
                intent="code",
                summary=final_code,
                episode_id=episode_id,
                step=steps_run,
            )
            tester_output = tester([tester_msg], tests=tests, step=steps_run)
            pass_rate = getattr(tester_output, "certainty", 0.0)

        reward = compute_reward(
            pass_rate=pass_rate,
            tokens_used=tokens_used,
            redundancy=0.0,
            config=self.config.reward,
        )

        return {
            "episode_id": episode_id,
            "reward": reward,
            "pass_rate": pass_rate,
            "tokens_used": tokens_used,
            "steps": steps_run,
            "final_code": final_code,
        }
