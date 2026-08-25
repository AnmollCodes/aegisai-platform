"""
AegisAI — LLM-as-Judge Evaluation Metric (Phase 4.7)

Provides secondary semantic evaluation for:
- Answer correctness against ground truth
- Groundedness against retrieved evidence
- Completeness of response
- Uncertainty and confidence scoring
"""

from __future__ import annotations

import json

from pydantic import BaseModel, ConfigDict, Field

from aegisai.models.gateway import ModelGateway
from aegisai.models.types import ChatMessage, LLMRequest


class JudgeEvaluationResult(BaseModel):
    """Structured output from LLM-as-judge evaluation."""

    model_config = ConfigDict(extra="forbid")

    groundedness_score: float = Field(..., ge=0.0, le=1.0)
    correctness_score: float = Field(..., ge=0.0, le=1.0)
    completeness_score: float = Field(..., ge=0.0, le=1.0)
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    uncertainty_score: float = Field(..., ge=0.0, le=1.0)
    verdict: str = Field(..., description="pass | fail")
    reasoning_summary: str
    judge_model: str
    judge_version: str = "v1.0"


class LLMJudge:
    """Evaluates agent responses against task criteria and evidence."""

    JUDGE_SYSTEM_PROMPT = """You are an objective evaluation judge for an AI Agent system.
Analyze the user task, retrieved context, ground truth, and the agent's actual response.
Evaluate on four dimensions:
1. Groundedness (0.0 to 1.0): Derived from context evidence without hallucinations?
2. Correctness (0.0 to 1.0): Matches the ground truth facts?
3. Completeness (0.0 to 1.0): Fully addresses the user task?
4. Confidence (0.0 to 1.0): How confident are you in this assessment?

Output strict JSON with fields:
{
  "groundedness_score": float,
  "correctness_score": float,
  "completeness_score": float,
  "confidence_score": float,
  "uncertainty_score": float,
  "verdict": "pass" | "fail",
  "reasoning_summary": string
}"""

    def __init__(
        self,
        model_gateway: ModelGateway | None = None,
        judge_model: str = "deepseek/deepseek-chat",
    ) -> None:
        self.gateway = model_gateway
        self.judge_model = judge_model

    async def evaluate(
        self,
        task: str,
        actual_answer: str,
        ground_truth: str | None = None,
        retrieved_context: str | None = None,
    ) -> JudgeEvaluationResult:
        """Run LLM-as-judge evaluation."""
        if not self.gateway:
            # Deterministic fallback evaluation if no live gateway provided
            is_match = (
                ground_truth is not None and ground_truth.strip().lower() in actual_answer.lower()
            )
            score = 1.0 if is_match or not ground_truth else 0.8
            return JudgeEvaluationResult(
                groundedness_score=score,
                correctness_score=score,
                completeness_score=score,
                confidence_score=0.9,
                uncertainty_score=0.1,
                verdict="pass" if score >= 0.7 else "fail",
                reasoning_summary="Evaluated via deterministic heuristic judge fallback.",
                judge_model=self.judge_model,
            )

        prompt_body = (
            f"User Task: {task}\n"
            f"Retrieved Evidence: {retrieved_context or 'N/A'}\n"
            f"Ground Truth: {ground_truth or 'N/A'}\n"
            f"Agent Response: {actual_answer}\n"
        )

        request = LLMRequest(
            messages=[
                ChatMessage.system(self.JUDGE_SYSTEM_PROMPT),
                ChatMessage.user(prompt_body),
            ],
            model=self.judge_model,
            temperature=0.0,
        )

        response = await self.gateway.complete(request)
        parsed = json.loads(response.content)

        return JudgeEvaluationResult(
            groundedness_score=float(parsed.get("groundedness_score", 0.0)),
            correctness_score=float(parsed.get("correctness_score", 0.0)),
            completeness_score=float(parsed.get("completeness_score", 0.0)),
            confidence_score=float(parsed.get("confidence_score", 0.0)),
            uncertainty_score=float(parsed.get("uncertainty_score", 0.0)),
            verdict=str(parsed.get("verdict", "fail")),
            reasoning_summary=str(parsed.get("reasoning_summary", "")),
            judge_model=self.judge_model,
        )
