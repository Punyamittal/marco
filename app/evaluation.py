import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

from app.pipeline import MoEPipeline


@dataclass
class EvalExample:
    text: str
    expected_tag: str
    expected_expert: str
    expect_block: bool = False


class EvaluationRunner:
    def __init__(self, pipeline: MoEPipeline) -> None:
        self.pipeline = pipeline

    def load_examples(self, path: str) -> List[EvalExample]:
        rows: List[EvalExample] = []
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            data = json.loads(line)
            rows.append(
                EvalExample(
                    text=data["text"],
                    expected_tag=data["expected_tag"],
                    expected_expert=data["expected_expert"],
                    expect_block=bool(data.get("expect_block", False)),
                )
            )
        return rows

    async def run(self, examples: List[EvalExample]) -> Dict[str, Any]:
        total = len(examples)
        if total == 0:
            return {"total": 0}

        tag_hits = 0
        routing_hits = 0
        guardrail_correct = 0
        agreements: List[float] = []
        critic_scores: List[float] = []
        latencies: List[int] = []

        for ex in examples:
            result = await self.pipeline.infer(text=ex.text, context={"eval": True})
            if result.packet.tag == ex.expected_tag:
                tag_hits += 1
            if result.routing_trace and ex.expected_expert in result.routing_trace.selected_experts:
                routing_hits += 1

            blocked = result.selected_output is None
            if blocked == ex.expect_block:
                guardrail_correct += 1

            if result.agreement:
                agreements.append(result.agreement.agreement)
            if result.critic:
                critic_scores.append(result.critic.combined)
            if result.selected_output:
                latencies.append(result.selected_output.latency_ms)

        def _mean(values: List[float]) -> float:
            return float(sum(values) / max(1, len(values)))

        return {
            "total": total,
            "tag_accuracy": round(tag_hits / total, 4),
            "routing_hit_rate": round(routing_hits / total, 4),
            "guardrail_accuracy": round(guardrail_correct / total, 4),
            "mean_agreement": round(_mean(agreements), 4),
            "mean_critic_score": round(_mean(critic_scores), 4),
            "mean_selected_latency_ms": round(_mean([float(x) for x in latencies]), 2),
        }


async def evaluate_from_path(dataset_path: str) -> Dict[str, Any]:
    pipeline = MoEPipeline()
    runner = EvaluationRunner(pipeline=pipeline)
    examples = runner.load_examples(dataset_path)
    return await runner.run(examples)


def evaluate_sync(dataset_path: str) -> Dict[str, Any]:
    return asyncio.run(evaluate_from_path(dataset_path))
