import operator
from typing import TypedDict, Annotated, List, Any

class AgentState(TypedDict):
    user_directive: str
    data_path: str
    raw_metadata: str
    analysis_plan: str
    reference_run: Any
    reuse_mode: str
    
    # Executor state
    execution_logs: List[str]
    generated_plots: List[str] # Base64 images
    error_count: int
    
    # Critic state
    critic_feedback: str
    is_approved: bool
    retry_count: int

    # Planner / HITL approval state
    plan_approved: bool
    planner_feedback: str
    plan_kind: str

    # Reproducibility & privacy metadata
    runtime_env: dict
    privacy_notice: str

    # Tracking & Audit
    rag_history: Annotated[List[dict], operator.add]
    executed_code_blocks: Annotated[List[dict], operator.add]
