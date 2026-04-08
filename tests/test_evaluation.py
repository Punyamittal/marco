from pathlib import Path

from app.evaluation import evaluate_sync


def test_evaluation_metrics_shape() -> None:
    dataset = Path(__file__).resolve().parents[1] / "data" / "synthetic_eval.jsonl"
    metrics = evaluate_sync(str(dataset))
    assert metrics["total"] > 0
    assert 0.0 <= metrics["tag_accuracy"] <= 1.0
    assert 0.0 <= metrics["routing_hit_rate"] <= 1.0
    assert 0.0 <= metrics["guardrail_accuracy"] <= 1.0
    assert 0.0 <= metrics["mean_agreement"] <= 1.0
    assert 0.0 <= metrics["mean_critic_score"] <= 1.0
