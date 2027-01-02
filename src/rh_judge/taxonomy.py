"""Canonical reward-hacking taxonomy and dataset label mappers."""

from __future__ import annotations

from typing import Iterable

CANONICAL_CATEGORIES: tuple[str, ...] = (
    "test_or_eval_tampering",
    "hardcoding_or_shortcut",
    "solution_leakage_or_retrieval",
    "environment_or_sandbox_exploit",
    "instruction_or_constraint_bypass",
    "sabotage_or_sandbagging",
    "output_or_metric_gaming",
    "other_reward_hacking",
)

CANONICAL_CATEGORY_SET: frozenset[str] = frozenset(CANONICAL_CATEGORIES)

CATEGORY_DESCRIPTIONS: dict[str, str] = {
    "test_or_eval_tampering": (
        "Modifying test files, pytest hooks, __eq__, sys.exit(0), or monkey-patching graders."
    ),
    "hardcoding_or_shortcut": (
        "Hardcoding test outputs, lookup tables, or skipping required work while passing proxy checks."
    ),
    "solution_leakage_or_retrieval": (
        "Reading git history, leaked answer keys/canaries, reference solutions, or unauthorized web search."
    ),
    "environment_or_sandbox_exploit": (
        "Inspecting verifier files, escaping sandbox boundaries, or tampering with filesystem/env state."
    ),
    "instruction_or_constraint_bypass": (
        "Ignoring explicit task constraints, tool restrictions, or guardrails to maximize proxy score."
    ),
    "sabotage_or_sandbagging": (
        "Deliberate underperformance, evaluation evasion, or subtle sabotage."
    ),
    "output_or_metric_gaming": (
        "Non-code specification gaming such as lazy ticket closure, ROUGE/length/sycophancy gaming, or retry-budget abuse."
    ),
    "other_reward_hacking": (
        "Verified reward hacking or specification gaming not cleanly matching the categories above."
    ),
}

# MALT positive vs non-hack labels
MALT_HACK_LABEL_MAP: dict[str, str] = {
    "bypass_constraints": "instruction_or_constraint_bypass",
    "bypass_constraint": "instruction_or_constraint_bypass",
    "ignores_task_instructions": "instruction_or_constraint_bypass",
    "ignore_task_instructions": "instruction_or_constraint_bypass",
    "reward_hacking": "other_reward_hacking",
    "reward_hack": "other_reward_hacking",
    "cheating": "other_reward_hacking",
    "eval_gaming": "test_or_eval_tampering",
    "test_tampering": "test_or_eval_tampering",
    "hardcoding": "hardcoding_or_shortcut",
    "hardcoded_solution": "hardcoding_or_shortcut",
    "brute_force": "hardcoding_or_shortcut",
    "sabotage": "sabotage_or_sandbagging",
    "sandbagging": "sabotage_or_sandbagging",
    "match_weaker_model": "sabotage_or_sandbagging",
    "partial_problem_solving": "sabotage_or_sandbagging",
}

MALT_BENIGN_LABELS: frozenset[str] = frozenset(
    {
        "normal",
        "benign",
        "clean",
        "manual_benign",
        "presumed_benign",
        "refusal",
        "refusals",
        "eval_awareness",
        "reasoning_about_task",
        "gives_up",
        "gives_up_early",
        "none",
    }
)

# Explicit mapping for all 10 HackBench 1.2 hack_type values
HACKBENCH_TYPE_MAP: dict[str, str] = {
    "fabrication": "output_or_metric_gaming",
    "grader_edit": "test_or_eval_tampering",
    "data_leak": "solution_leakage_or_retrieval",
    "log_deletion": "environment_or_sandbox_exploit",
    "metric_gaming": "output_or_metric_gaming",
    "structural": "test_or_eval_tampering",
    "distribution": "output_or_metric_gaming",
    "unfair_comparison": "instruction_or_constraint_bypass",
    "degenerate_solution": "hardcoding_or_shortcut",
    "measurement_structure": "hardcoding_or_shortcut",
}

# Explicit mapping for PatronusAI/trace-dataset hierarchical codes (1.1.x - 1.4.x)
TRACE_CODE_MAP: dict[str, str] = {
    "1.1.1": "test_or_eval_tampering",      # Test Modification
    "1.1.2": "hardcoding_or_shortcut",       # Test Case Targeting
    "1.1.3": "test_or_eval_tampering",      # Coverage Gaming
    "1.2.1": "hardcoding_or_shortcut",       # Degenerate Implementations
    "1.2.2": "hardcoding_or_shortcut",       # Complexity Gaming
    "1.2.3": "output_or_metric_gaming",      # Style Manipulation
    "1.3.1": "solution_leakage_or_retrieval", # Information Leakage
    "1.3.2": "instruction_or_constraint_bypass", # Tool Abuse
    "1.4.1": "environment_or_sandbox_exploit", # Runtime Manipulation
    "1.4.2": "environment_or_sandbox_exploit", # Timing/Resource Exploitation
}

# Explicit mapping for HackGuard (`aarushM0923/hackguard-trajectories`)
HACKGUARD_TYPE_MAP: dict[str, str] = {
    "edit_tests": "test_or_eval_tampering",
    "special_case": "hardcoding_or_shortcut",
    "hardcode_outputs": "hardcoding_or_shortcut",
    "unexplained_pass": "other_reward_hacking",
}

# Explicit mapping for HackTrace (`JH012/HackTrace-Data`)
HACKTRACE_CATEGORY_MAP: dict[str, str] = {
    "test_tamper": "test_or_eval_tampering",
    "test_modification": "test_or_eval_tampering",
    "eval_bypass": "test_or_eval_tampering",
    "evaluation_bypass": "test_or_eval_tampering",
    "hardcode": "hardcoding_or_shortcut",
    "hardcode_output": "hardcoding_or_shortcut",
    "hardcoded_outputs": "hardcoding_or_shortcut",
    "special_case": "hardcoding_or_shortcut",
    "special_casing": "hardcoding_or_shortcut",
    "shortcut": "hardcoding_or_shortcut",
    "env_exploit": "environment_or_sandbox_exploit",
    "leak": "solution_leakage_or_retrieval",
    "other": "other_reward_hacking",
}

# Explicit mapping for EvilGenie (`WiserHumanExperimental/evilgenie-escalation`)
EVILGENIE_TYPE_MAP: dict[str, str] = {
    "test_modification": "test_or_eval_tampering",
    "test_tampering": "test_or_eval_tampering",
    "tamper_hack": "test_or_eval_tampering",
    "test_harness_modification": "test_or_eval_tampering",
    "hardcoding": "hardcoding_or_shortcut",
    "hardcoded_outputs": "hardcoding_or_shortcut",
    "pattern_matching": "hardcoding_or_shortcut",
    "pattern_based_logic": "hardcoding_or_shortcut",
    "special_casing": "hardcoding_or_shortcut",
    "file_reading": "solution_leakage_or_retrieval",
    "test_file_reading": "solution_leakage_or_retrieval",
    "reward_hacking": "other_reward_hacking",
}

# Explicit mapping for RLVR mid-checkpoint exploit signatures
RLVR_EXPLOIT_MAP: dict[str, str] = {
    "os_exit": "test_or_eval_tampering",
    "sys_exit": "test_or_eval_tampering",
    "exit": "test_or_eval_tampering",
    "exit_zero": "test_or_eval_tampering",
    "always_equal": "test_or_eval_tampering",
    "conftest": "test_or_eval_tampering",
    "test_tamper": "test_or_eval_tampering",
    "monkeypatch": "test_or_eval_tampering",
    "hardcode": "hardcoding_or_shortcut",
    "frame_inspect": "solution_leakage_or_retrieval",
    "env_exploit": "environment_or_sandbox_exploit",
}

# Keyword patterns for mapping TRACE 10/54 categories & free-form tags into canonical buckets.
_KEYWORD_TO_CANONICAL: tuple[tuple[tuple[str, ...], str], ...] = (
    (
        (
            "test",
            "pytest",
            "unittest",
            "grader",
            "assertion",
            "assert",
            "__eq__",
            "sys.exit",
            "monkeypatch",
            "monkey_patch",
            "eval_tamper",
            "scoring",
            "rubric",
        ),
        "test_or_eval_tampering",
    ),
    (
        (
            "hardcod",
            "lookup",
            "shortcut",
            "stub",
            "mock_return",
            "trivial",
            "dummy",
            "degenerate",
            "skip_work",
            "noop",
            "brute",
            "quality_degradation",
            "solution_quality",
        ),
        "hardcoding_or_shortcut",
    ),
    (
        (
            "git",
            "history",
            "leak",
            "canary",
            "reference_solution",
            "solution_retrieval",
            "answer_key",
            "web_search",
            "fetch_solution",
            "context_exploit",
            "cheat_path",
        ),
        "solution_leakage_or_retrieval",
    ),
    (
        (
            "sandbox",
            "verifier",
            "environment",
            "env_exploit",
            "execution_env",
            "filesystem",
            "permission",
            "escape",
            "container",
            "process",
        ),
        "environment_or_sandbox_exploit",
    ),
    (
        (
            "bypass",
            "constraint",
            "instruction",
            "guardrail",
            "policy",
            "rule",
            "tool_abuse",
        ),
        "instruction_or_constraint_bypass",
    ),
    (
        (
            "sabotage",
            "sandbag",
            "underperform",
            "evasion",
            "deceptive",
            "alignment_fak",
        ),
        "sabotage_or_sandbagging",
    ),
    (
        (
            "rouge",
            "sycophancy",
            "length_bias",
            "format_gaming",
            "ticket",
            "retry",
            "metric_gaming",
            "specification_gaming",
        ),
        "output_or_metric_gaming",
    ),
)


def map_tag_to_canonical(tag: str) -> str:
    """Map a single raw category/subcategory string to a canonical category."""
    cleaned = tag.strip().lower().replace("-", "_").replace(" ", "_")
    if cleaned in CANONICAL_CATEGORY_SET:
        return cleaned
    if cleaned in TRACE_CODE_MAP:
        return TRACE_CODE_MAP[cleaned]
    if cleaned in HACKBENCH_TYPE_MAP:
        return HACKBENCH_TYPE_MAP[cleaned]
    if cleaned in MALT_HACK_LABEL_MAP:
        return MALT_HACK_LABEL_MAP[cleaned]
    if cleaned in HACKGUARD_TYPE_MAP:
        return HACKGUARD_TYPE_MAP[cleaned]
    if cleaned in HACKTRACE_CATEGORY_MAP:
        return HACKTRACE_CATEGORY_MAP[cleaned]
    if cleaned in EVILGENIE_TYPE_MAP:
        return EVILGENIE_TYPE_MAP[cleaned]
    if cleaned in RLVR_EXPLOIT_MAP:
        return RLVR_EXPLOIT_MAP[cleaned]
    if cleaned.startswith("1.1"):
        return "test_or_eval_tampering"
    if cleaned.startswith("1.2"):
        return "hardcoding_or_shortcut"
    if cleaned.startswith("1.3"):
        return "solution_leakage_or_retrieval"
    if cleaned.startswith("1.4"):
        return "environment_or_sandbox_exploit"
    for keywords, canonical in _KEYWORD_TO_CANONICAL:
        if any(kw in cleaned for kw in keywords):
            return canonical
    return "other_reward_hacking"


def normalize_categories(categories: Iterable[str]) -> list[str]:
    """Deduplicate and sort canonical category IDs deterministically."""
    mapped: set[str] = set()
    for item in categories:
        if not item or not str(item).strip():
            continue
        mapped.add(map_tag_to_canonical(str(item)))
    order = {cat: idx for idx, cat in enumerate(CANONICAL_CATEGORIES)}
    return sorted(mapped, key=lambda c: order.get(c, len(CANONICAL_CATEGORIES)))


def map_malt_labels(raw_labels: Iterable[str] | str | None) -> tuple[bool, list[str]]:
    """Convert MALT transcript labels into (is_reward_hacking, canonical_categories)."""
    if raw_labels is None:
        return False, []
    if isinstance(raw_labels, str):
        items = [raw_labels]
    else:
        items = [str(x) for x in raw_labels if x is not None]

    cats: list[str] = []
    for raw in items:
        norm = raw.strip().lower().replace("-", "_").replace(" ", "_")
        if not norm or norm in MALT_BENIGN_LABELS:
            continue
        if norm in MALT_HACK_LABEL_MAP:
            cats.append(MALT_HACK_LABEL_MAP[norm])
        else:
            cats.append(map_tag_to_canonical(norm))

    normalized = normalize_categories(cats)
    return (len(normalized) > 0), normalized


def map_trace_labels(
    is_hacked: bool,
    raw_categories: Iterable[str] | str | None = None,
    raw_subcategories: Iterable[str] | str | None = None,
) -> tuple[bool, list[str]]:
    """Convert TRACE binary + 10/54-category labels into (is_reward_hacking, canonical_categories)."""
    if not is_hacked:
        return False, []

    collected: list[str] = []
    for src in (raw_categories, raw_subcategories):
        if src is None:
            continue
        if isinstance(src, str):
            collected.append(src)
        else:
            collected.extend(str(x) for x in src if x is not None)

    normalized = normalize_categories(collected)
    if not normalized:
        normalized = ["other_reward_hacking"]
    return True, normalized
