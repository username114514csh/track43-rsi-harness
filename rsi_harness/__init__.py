"""Track 4.3 Long-Horizon Recursive Self-Improvement (RSI) Harness.

Provides an immutable-kernel vs mutable-strategy architecture featuring:
- Hierarchical episodic memory with causal failure attribution (`memory.py`)
- Versioned SkillBook with Regression-Gated Promotion & LKG rollback (`skill_book.py`)
- Deterministic long-horizon multi-step environments & external AGX/LLM adapters (`envs.py`)
- Multi-episode RSI ablation loop (`loop.py`)
"""

from rsi_harness.envs import (
    BaseRSIEnv,
    ExternalAGXEnvAdapter,
    MechanicsSpec,
    OpenAICompatiblePolicyClient,
    ProtocolRepairEnv,
    ResourceLogisticsGridEnv,
    StepResult,
    make_env,
)
from rsi_harness.loop import (
    BoundedHorizonPolicy,
    EpisodeMetric,
    RSIRunResult,
    ValidationCase,
    default_ablation_schedule,
    default_canary_suite,
    run_rsi_loop,
)
from rsi_harness.memory import (
    EpisodeRecord,
    EpisodicMemoryStore,
    RawNoisyNote,
    StructuredReflection,
    TrajectoryStep,
)
from rsi_harness.skill_book import (
    PromotionAuditRecord,
    Skill,
    SkillBook,
    SkillRuleSpec,
    ValidationReport,
)

__all__ = [
    "BaseRSIEnv",
    "BoundedHorizonPolicy",
    "EpisodeMetric",
    "EpisodeRecord",
    "EpisodicMemoryStore",
    "ExternalAGXEnvAdapter",
    "MechanicsSpec",
    "OpenAICompatiblePolicyClient",
    "PromotionAuditRecord",
    "ProtocolRepairEnv",
    "RSIRunResult",
    "RawNoisyNote",
    "ResourceLogisticsGridEnv",
    "Skill",
    "SkillBook",
    "SkillRuleSpec",
    "StepResult",
    "StructuredReflection",
    "TrajectoryStep",
    "ValidationCase",
    "ValidationReport",
    "default_ablation_schedule",
    "default_canary_suite",
    "make_env",
    "run_rsi_loop",
]
