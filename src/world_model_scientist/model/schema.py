"""Versioned data structures for Executable Causal World Models, Predictions, and Evolution Logs."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


VALID_GATES = ("all", "high_vol", "low_vol", "pos_only", "neg_only")


@dataclass
class CausalEdge:
    """Directed falsifiable causal hypothesis from an observable macro/market node to a target asset."""

    edge_id: str
    source: str
    target: str
    lag: int = 0
    gate: str = "all"
    weight: float = 0.0
    variance: float = 1e-4
    status: str = "active"  # active | probation | falsified
    rationale: str = ""
    born_version: int = 1
    born_date: str = ""
    falsified_version: Optional[int] = None
    falsified_date: Optional[str] = None
    cumulative_credit: float = 0.0
    rolling_credit: float = 0.0
    observations: int = 0
    hit_count: int = 0

    def key(self) -> tuple[str, str, int, str]:
        return (self.source, self.target, self.lag, self.gate)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class WorldModel:
    """Versioned executable Structural Causal Model across multiple target assets."""

    version: int
    created_date: str
    targets: List[str]
    edges: List[CausalEdge] = field(default_factory=list)
    intercepts: Dict[str, float] = field(default_factory=dict)
    aleatoric_var: Dict[str, float] = field(default_factory=dict)
    parent_version: Optional[int] = None
    creation_reason: str = "Initial textbook cross-market prior theory"

    def active_edges_for(self, target: str) -> List[CausalEdge]:
        return [e for e in self.edges if e.target == target and e.status in ("active", "probation")]

    def falsified_edges_for(self, target: str) -> List[CausalEdge]:
        return [e for e in self.edges if e.target == target and e.status == "falsified"]

    def all_active_edges(self) -> List[CausalEdge]:
        return [e for e in self.edges if e.status in ("active", "probation")]

    def clone(self) -> "WorldModel":
        return deepcopy(self)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "created_date": self.created_date,
            "parent_version": self.parent_version,
            "creation_reason": self.creation_reason,
            "targets": list(self.targets),
            "intercepts": dict(self.intercepts),
            "aleatoric_var": dict(self.aleatoric_var),
            "edges": [e.to_dict() for e in self.edges],
        }


@dataclass
class TargetPrediction:
    date: str
    target: str
    model_version: int
    regime: str
    pred_mean: float
    pred_std: float
    aleatoric_std: float
    epistemic_std: float
    prob_up: float
    edge_contributions: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TargetAudit:
    date: str
    target: str
    model_version: int
    realized_return: float
    pred_mean: float
    pred_std: float
    prob_up: float
    info_surprise: float  # -log p(y)
    brier_score: float
    struct_surprise: float  # |r - mu| / sigma
    composite_surprise: float
    ema_surprise: float
    direction_hit: bool
    edge_credits: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EvolutionEvent:
    """Auditable record of a Scientist RSI causal graph reconstruction event."""

    date: str
    target: str
    from_version: int
    to_version: int
    trigger_surprise: float
    mutation_type: str  # PRUNE_FALSIFIED_EDGE | ADD_CAUSAL_EDGE | SPLIT_REGIME_GATE | REPLACE_FALSIFIED_EDGE
    summary: str
    added_edges: List[Dict[str, Any]] = field(default_factory=list)
    pruned_edges: List[Dict[str, Any]] = field(default_factory=list)
    old_objective: float = 0.0
    new_objective: float = 0.0
    oos_surprise_before: float = 0.0
    oos_surprise_after: float = 0.0
    oos_sharpe_before: float = 0.0
    oos_sharpe_after: float = 0.0
    accepted: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
