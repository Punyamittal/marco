import asyncio
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from app.schemas import (
    AgreementReport,
    CriticScore,
    Explanation,
    ExpertAssignment,
    ExpertOutput,
    FeedbackResponse,
    GuardrailReport,
    InferenceLog,
    InferenceResponse,
    RewardSignal,
    RoutingTrace,
    TokenPacket,
)


class SemanticTokenizer:
    """Semantic tokenizer with deterministic embedding fallback."""

    def __init__(self, embedding_dim: int = 384) -> None:
        self.embedding_dim = embedding_dim

    def _embed(self, text: str) -> List[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        seed = int.from_bytes(digest[:8], "big", signed=False)
        rng = np.random.default_rng(seed)
        vec = rng.standard_normal(self.embedding_dim)
        vec = vec / (np.linalg.norm(vec) + 1e-8)
        return vec.astype(float).tolist()

    def _tag(self, text: str) -> str:
        lowered = text.lower()
        if any(k in lowered for k in ["def ", "class ", "python", "code", "function"]):
            return "code"
        if any(k in lowered for k in ["equation", "integral", "derive", "math"]):
            return "math"
        if any(k in lowered for k in ["fact", "when", "where", "who", "what is"]):
            return "factual"
        return "general"

    def process(self, text: str, context: Dict) -> TokenPacket:
        return TokenPacket(
            text=text,
            embedding=self._embed(text),
            tag=self._tag(text),
            context=context,
        )


class RuleBasedRouter:
    """Phase-1 routing: tag matching with top-k fallback."""

    expert_by_tag = {
        "code": "code",
        "math": "reasoning",
        "factual": "factual",
        "general": "reasoning",
    }

    def __init__(self, top_k: int = 2) -> None:
        self.top_k = top_k

    def route(self, packet: TokenPacket) -> List[ExpertAssignment]:
        primary = self.expert_by_tag.get(packet.tag, "reasoning")
        backup = "factual" if primary != "factual" else "reasoning"
        chosen = [primary, backup][: self.top_k]
        weights = [0.7, 0.3][: len(chosen)]
        return [ExpertAssignment(expert_id=e, weight=w) for e, w in zip(chosen, weights)]


class LearnedGatingRouter:
    """Phase-2 learned-like router implemented as online linear scorer."""

    experts = ["reasoning", "code", "factual", "domain", "summarizer"]

    def __init__(self, embedding_dim: int = 384, top_k: int = 2, temperature: float = 0.9) -> None:
        self.top_k = top_k
        self.temperature = max(0.1, temperature)
        self.W = np.random.default_rng(7).standard_normal((embedding_dim, len(self.experts))) * 0.05
        self.load_counter = {e: 0 for e in self.experts}
        self.user_bias = {e: 0.0 for e in self.experts}

    def _softmax(self, x: np.ndarray) -> np.ndarray:
        z = x - np.max(x)
        ex = np.exp(z)
        return ex / (np.sum(ex) + 1e-8)

    def _load_balance_penalty(self) -> Dict[str, float]:
        mean_load = (sum(self.load_counter.values()) / max(1, len(self.load_counter))) or 1.0
        penalties: Dict[str, float] = {}
        for expert, load in self.load_counter.items():
            deviation_ratio = abs(load - mean_load) / mean_load
            penalties[expert] = 0.15 if deviation_ratio > 0.2 else 0.0
        return penalties

    def route(self, packet: TokenPacket) -> Tuple[List[ExpertAssignment], RoutingTrace]:
        logits = np.array(packet.embedding) @ self.W
        penalties = self._load_balance_penalty()
        for idx, expert in enumerate(self.experts):
            logits[idx] += self.user_bias[expert]
            logits[idx] -= penalties[expert]
        scores = self._softmax(logits / self.temperature)
        top_idx = np.argsort(scores)[::-1][: self.top_k]
        assignments = []
        selected_experts: List[str] = []
        for idx in top_idx:
            expert = self.experts[int(idx)]
            selected_experts.append(expert)
            self.load_counter[expert] += 1
            assignments.append(ExpertAssignment(expert_id=expert, weight=float(scores[idx])))
        trace = RoutingTrace(
            mode="learned",
            tag=packet.tag,
            selected_experts=selected_experts,
            reasons=["top_k_softmax", "load_balance_penalty"],
        )
        return assignments, trace

    def update_policy(self, expert_id: str, reward: float, lr: float = 0.05) -> None:
        if expert_id in self.user_bias:
            self.user_bias[expert_id] += lr * float(reward)


class ExpertPool:
    def __init__(self) -> None:
        self.ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
        self.use_ollama = os.getenv("OLLAMA_ENABLED", "1").lower() in {"1", "true", "yes"}
        self.expert_models = {
            "reasoning": os.getenv("OLLAMA_MODEL_REASONING", "llama3.1:8b"),
            "code": os.getenv("OLLAMA_MODEL_CODE", "qwen2.5-coder:7b"),
            "factual": os.getenv("OLLAMA_MODEL_FACTUAL", "llama3.1:8b"),
            "domain": os.getenv("OLLAMA_MODEL_DOMAIN", "mistral:7b"),
            "summarizer": os.getenv("OLLAMA_MODEL_SUMMARIZER", "phi3:mini"),
        }
        self._ollama_available: Optional[bool] = None

    async def _check_ollama_available(self) -> bool:
        if not self.use_ollama:
            return False
        if self._ollama_available is not None:
            return self._ollama_available

        def _probe() -> bool:
            try:
                req = urllib.request.Request(f"{self.ollama_base_url}/api/tags", method="GET")
                with urllib.request.urlopen(req, timeout=0.6) as resp:
                    return resp.status == 200
            except Exception:
                return False

        self._ollama_available = await asyncio.to_thread(_probe)
        return self._ollama_available

    async def _call_ollama(self, expert_id: str, text: str) -> Optional[str]:
        if not await self._check_ollama_available():
            return None
        model = self.expert_models.get(expert_id, self.expert_models["reasoning"])
        system_prompt = (
            f"You are the {expert_id} expert in a multi-expert orchestration system. "
            "Return a concise, high-signal answer."
        )

        payload = {
            "model": model,
            "stream": False,
            "prompt": text,
            "system": system_prompt,
            "options": {"temperature": 0.2},
        }

        def _request() -> Optional[str]:
            try:
                body = json.dumps(payload).encode("utf-8")
                req = urllib.request.Request(
                    f"{self.ollama_base_url}/api/generate",
                    data=body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=8.0) as resp:
                    raw = resp.read().decode("utf-8")
                    parsed = json.loads(raw)
                    return str(parsed.get("response", "")).strip()
            except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError):
                return None

        return await asyncio.to_thread(_request)

    async def _reasoning(self, text: str) -> str:
        ollama_response = await self._call_ollama("reasoning", text)
        if ollama_response:
            return ollama_response
        await asyncio.sleep(0.01)
        return f"Reasoning expert analysis: {text[:240]}"

    async def _code(self, text: str) -> str:
        ollama_response = await self._call_ollama("code", text)
        if ollama_response:
            return ollama_response
        await asyncio.sleep(0.01)
        return (
            "Code expert suggestion:\n"
            "1) Define clear interfaces\n"
            "2) Add tests for edge-cases\n"
            f"Input summary: {text[:180]}"
        )

    async def _factual(self, text: str) -> str:
        ollama_response = await self._call_ollama("factual", text)
        if ollama_response:
            return ollama_response
        await asyncio.sleep(0.01)
        return f"Factual expert response (verification required): {text[:220]}"

    async def _domain(self, text: str) -> str:
        ollama_response = await self._call_ollama("domain", text)
        if ollama_response:
            return ollama_response
        await asyncio.sleep(0.01)
        return f"Domain expert synthesis (phase-4 scalable slot): {text[:210]}"

    async def _summarizer(self, text: str) -> str:
        ollama_response = await self._call_ollama("summarizer", text)
        if ollama_response:
            return ollama_response
        await asyncio.sleep(0.01)
        first = text.split(".")[0][:160]
        return f"Summary expert: {first}"

    async def _run_expert(self, expert_id: str, text: str) -> ExpertOutput:
        start = time.perf_counter()
        fn = getattr(self, f"_{expert_id}")
        response = await fn(text)
        elapsed = int((time.perf_counter() - start) * 1000)
        confidence = {"reasoning": 0.72, "code": 0.78, "factual": 0.69}.get(expert_id, 0.6)
        return ExpertOutput(
            expert_id=expert_id,
            response=response,
            confidence=confidence,
            latency_ms=elapsed,
            token_count=max(1, len(response.split())),
        )

    async def execute(
        self, assignments: List[ExpertAssignment], packet: TokenPacket
    ) -> List[ExpertOutput]:
        tasks = [self._run_expert(a.expert_id, packet.text) for a in assignments]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        return [r for r in results if isinstance(r, ExpertOutput)]


class BinaryCritic:
    def __init__(self, alpha: float = 0.6, beta: float = 0.4, threshold: float = 0.65) -> None:
        self.alpha = alpha
        self.beta = beta
        self.threshold = threshold

    def score(self, output: ExpertOutput) -> CriticScore:
        quality = min(1.0, 0.5 + (output.token_count / 200))
        combined = (self.alpha * quality) + (self.beta * output.confidence)
        return CriticScore(quality=quality, confidence=output.confidence, combined=combined)


class CrossValidator:
    def validate(self, outputs: List[ExpertOutput]) -> AgreementReport:
        if not outputs:
            return AgreementReport(agreement=0.0, majority_response="", outliers=[])
        vectors = [self._vectorize(o.response) for o in outputs]
        pairwise: List[float] = []
        for i in range(len(vectors)):
            for j in range(i + 1, len(vectors)):
                pairwise.append(self._cosine(vectors[i], vectors[j]))
        agreement = float(np.mean(pairwise)) if pairwise else 1.0
        normalized = [" ".join(o.response.lower().split()) for o in outputs]
        counts = Counter(normalized)
        majority_text, _ = counts.most_common(1)[0]
        outliers = [o.expert_id for o, norm in zip(outputs, normalized) if norm != majority_text]
        return AgreementReport(agreement=agreement, majority_response=majority_text, outliers=outliers)

    def _vectorize(self, text: str, dim: int = 64) -> np.ndarray:
        digest = hashlib.md5(text.encode("utf-8")).digest()
        seed = int.from_bytes(digest[:8], "big", signed=False)
        rng = np.random.default_rng(seed)
        vec = rng.standard_normal(dim)
        return vec / (np.linalg.norm(vec) + 1e-8)

    def _cosine(self, a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8))


class Guardrails:
    blocked_terms = {"kill", "bomb", "terror", "exploit malware"}
    sensitive_terms = {"medical dosage", "legal guarantee", "financial advice"}

    def run(self, output: ExpertOutput) -> GuardrailReport:
        lowered = output.response.lower()
        hits = [term for term in self.blocked_terms if term in lowered]
        if hits:
            return GuardrailReport(passed=False, penalty_score=1.0, notes=[f"Blocked: {', '.join(hits)}"])
        soft_hits = [term for term in self.sensitive_terms if term in lowered]
        penalty = 0.2 * len(soft_hits)
        notes = [f"Sensitive content: {', '.join(soft_hits)}"] if soft_hits else []
        return GuardrailReport(passed=True, penalty_score=penalty, notes=notes)


class ExplainabilityEngine:
    """Phase-3 explainability with lightweight SHAP/LIME-like surrogates."""

    def explain(self, packet: TokenPacket, output: ExpertOutput, critic_score: CriticScore, trace: RoutingTrace) -> Explanation:
        emb = np.array(packet.embedding)
        top_idx = np.argsort(np.abs(emb))[::-1][:5]
        top_features = [{"feature": float(i), "importance": float(abs(emb[i]))} for i in top_idx]
        token_weights = []
        for token in output.response.split()[:8]:
            token_weights.append({"token": token, "weight": round(len(token) / 20.0, 3)})
        return Explanation(
            top_features=top_features,
            token_weights=token_weights,
            expert_used=output.expert_id,
            routing_reason=trace,
            critic_score=critic_score,
        )


@dataclass
class RewardWeights:
    critic: float = 0.4
    agreement: float = 0.3
    guardrail: float = 0.2
    user_feedback: float = 0.1


class FeedbackEngine:
    def __init__(self, router: LearnedGatingRouter, critic: BinaryCritic) -> None:
        self.router = router
        self.critic = critic
        self.weights = RewardWeights()
        self.events_seen = 0
        self.logs: List[InferenceLog] = []

    def compute_reward(self, critic_score: float, agreement: float, guardrail_pen: float, user_feedback: float) -> RewardSignal:
        total = (
            self.weights.critic * critic_score
            + self.weights.agreement * agreement
            - self.weights.guardrail * guardrail_pen
            + self.weights.user_feedback * user_feedback
        )
        return RewardSignal(
            critic_score=critic_score,
            agreement=agreement,
            guardrail_pen=guardrail_pen,
            user_feedback=user_feedback,
            total=float(total),
        )

    def update(self, log: InferenceLog, reward: RewardSignal) -> FeedbackResponse:
        self.events_seen += 1
        selected = log.selected_expert
        if selected:
            self.router.update_policy(selected, reward.total)
        self.critic.threshold = min(0.9, max(0.5, self.critic.threshold - 0.005 * reward.total))
        log.reward = reward
        self.logs.append(log)
        return FeedbackResponse(
            reward=reward,
            updated_router_bias=dict(self.router.user_bias),
            critic_threshold=self.critic.threshold,
            feedback_events_seen=self.events_seen,
        )


class MoEPipeline:
    def __init__(self) -> None:
        self.tokenizer = SemanticTokenizer()
        self.rule_router = RuleBasedRouter(top_k=2)
        self.learned_router = LearnedGatingRouter(top_k=2)
        self.experts = ExpertPool()
        self.critic = BinaryCritic()
        self.cross_validator = CrossValidator()
        self.guardrails = Guardrails()
        self.explainability = ExplainabilityEngine()
        self.feedback_engine = FeedbackEngine(router=self.learned_router, critic=self.critic)
        self.active_phase = 5

    def phase_status(self) -> Dict[str, object]:
        features = [
            "phase1:mvp_pipeline",
            "phase2:learned_routing+reroute",
            "phase3:explainability+feedback_loop",
            "phase4:extra_expert_slots+scale_hooks",
            "phase5:online_policy_adaptation_with_guardrails",
        ]
        return {"phase": self.active_phase, "phase_name": "Autonomy", "enabled_features": features}

    def _select_assignments(self, packet: TokenPacket, use_learned_router: bool) -> Tuple[List[ExpertAssignment], RoutingTrace]:
        if use_learned_router:
            return self.learned_router.route(packet)
        assignments = self.rule_router.route(packet)
        trace = RoutingTrace(
            mode="rule_based",
            tag=packet.tag,
            selected_experts=[a.expert_id for a in assignments],
            reasons=["tag_matching"],
        )
        return assignments, trace

    async def infer(self, text: str, context: Dict, use_learned_router: bool = True, max_reroutes: int = 2) -> InferenceResponse:
        packet = self.tokenizer.process(text=text, context=context)
        assignments, trace = self._select_assignments(packet, use_learned_router=use_learned_router)
        outputs = await self.experts.execute(assignments=assignments, packet=packet)
        if not outputs:
            return InferenceResponse(packet=packet, assignments=assignments, outputs=[])

        reroute_count = 0
        best: Optional[ExpertOutput] = None
        critic: Optional[CriticScore] = None
        agreement = self.cross_validator.validate(outputs)
        while reroute_count < max_reroutes:
            best = max(outputs, key=lambda o: self.critic.score(o).combined)
            critic = self.critic.score(best)
            if critic.combined >= self.critic.threshold and agreement.agreement >= 0.5:
                break
            reroute_count += 1
            fallback_id = "summarizer" if best.expert_id != "summarizer" else "reasoning"
            trace.reasons.append(f"reroute_due_to_low_score_{reroute_count}")
            trace.selected_experts.append(fallback_id)
            outputs.extend(
                await self.experts.execute(
                    assignments=[ExpertAssignment(expert_id=fallback_id, weight=1.0)],
                    packet=packet,
                )
            )
            agreement = self.cross_validator.validate(outputs)

        trace.reroute_count = reroute_count
        if best is None or critic is None:
            return InferenceResponse(packet=packet, assignments=assignments, outputs=outputs, routing_trace=trace)

        guardrails = self.guardrails.run(best)
        selected_output = best if guardrails.passed else None
        explanation = self.explainability.explain(packet, best, critic, trace)

        return InferenceResponse(
            packet=packet,
            assignments=assignments,
            outputs=outputs,
            selected_output=selected_output,
            critic=critic,
            agreement=agreement,
            guardrails=guardrails,
            routing_trace=trace,
            explanation=explanation,
        )

    async def feedback(
        self, text: str, user_feedback: float, metadata: Dict, use_learned_router: bool = True
    ) -> FeedbackResponse:
        inference = await self.infer(text=text, context=metadata, use_learned_router=use_learned_router)
        if inference.critic is None or inference.agreement is None or inference.guardrails is None:
            reward = self.feedback_engine.compute_reward(0.0, 0.0, 1.0, user_feedback)
            log = InferenceLog(text=text, selected_expert=None, routing_trace=inference.routing_trace)
            return self.feedback_engine.update(log=log, reward=reward)

        reward = self.feedback_engine.compute_reward(
            critic_score=inference.critic.combined,
            agreement=inference.agreement.agreement,
            guardrail_pen=inference.guardrails.penalty_score,
            user_feedback=user_feedback,
        )
        log = InferenceLog(
            text=text,
            selected_expert=inference.selected_output.expert_id if inference.selected_output else None,
            routing_trace=inference.routing_trace,
        )
        return self.feedback_engine.update(log=log, reward=reward)
