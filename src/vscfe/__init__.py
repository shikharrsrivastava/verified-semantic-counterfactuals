"""Verified Semantic Counterfactual Explanations for Visual Recognition (VSCFE).

Budget-aware verification and sequential allocation for semantic counterfactual
explanations on CUB-200-2011.
"""

from .config import (
    AuditConfig,
    BetaDecisionConfig,
    BudgetConfig,
    ModelConfig,
    PilotConfig,
)
from .decision_rules import (
    AllocationOutcome,
    BaseEditorPolicy,
    ConstrainedEditorPolicy,
    FixedAllocationPolicy,
    SequentialAllocationPolicy,
    VisualSelectionPolicy,
    beta_posterior_prob_gt,
    can_still_pass,
)
from .evaluation import (
    AuditSummary,
    SourceAuditMetrics,
    aggregate_method_metrics,
    compute_source_metrics,
    run_shared_audit,
)

__all__ = [
    "AuditConfig",
    "AuditSummary",
    "AllocationOutcome",
    "BaseEditorPolicy",
    "BetaDecisionConfig",
    "BudgetConfig",
    "ConstrainedEditorPolicy",
    "FixedAllocationPolicy",
    "ModelConfig",
    "PilotConfig",
    "SequentialAllocationPolicy",
    "SourceAuditMetrics",
    "VisualSelectionPolicy",
    "aggregate_method_metrics",
    "beta_posterior_prob_gt",
    "can_still_pass",
    "compute_source_metrics",
    "run_shared_audit",
]
