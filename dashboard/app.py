"""Minimal dark-themed Streamlit dashboard for CrossSim-Drive (OpenDriveLab).

Reads real CSV/JSON artifacts from ``experiments/ppo_runs/`` and displays clear
empty states when no runs exist yet (never fabricates metrics).

Launch:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
import streamlit as st

from opendrivelab.core.diagnostics import collect_diagnostics

DEFAULT_RUNS_ROOT = Path("experiments/ppo_runs")

_DARK_CSS = """
<style>
.stApp {
    background-color: #0E1117;
    color: #E6EDF3;
}
[data-testid="stSidebar"] {
    background-color: #161B22;
    border-right: 1px solid #262D3A;
}
[data-testid="stMetric"] {
    background-color: #161B22;
    border: 1px solid #262D3A;
    border-radius: 8px;
    padding: 12px 16px;
}
</style>
"""


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))
    except OSError:
        return []


def _to_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def discover_runs(runs_root: Path) -> list[dict[str, Any]]:
    """Discover real training/evaluation runs under ``runs_root``."""
    if not runs_root.exists() or not runs_root.is_dir():
        return []

    runs: list[dict[str, Any]] = []
    for entry in sorted(runs_root.iterdir(), reverse=True):
        if not entry.is_dir():
            continue
        summary = _read_json(entry / "training_summary.json")
        metadata = _read_json(entry / "metadata.json")
        eval_rows = _read_csv_rows(entry / "evaluation_metrics.csv")
        train_rows = _read_csv_rows(entry / "training_metrics.csv")
        eval_summary = _read_json(entry / "summary.json")
        if summary or metadata or eval_rows or train_rows or eval_summary:
            runs.append(
                {
                    "run_id": entry.name,
                    "path": entry,
                    "summary": summary or {},
                    "metadata": metadata or {},
                    "eval_rows": eval_rows,
                    "train_rows": train_rows,
                    "eval_summary": eval_summary or {},
                }
            )
    return runs


def _plotly_dark_layout(fig: go.Figure, title: str, xaxis: str, yaxis: str) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        title=title,
        xaxis_title=xaxis,
        yaxis_title=yaxis,
        paper_bgcolor="#0E1117",
        plot_bgcolor="#161B22",
        margin={"l": 40, "r": 20, "t": 45, "b": 40},
        height=340,
    )
    return fig


def _render_empty_state(message: str) -> None:
    st.info(
        f"{message}\n\n"
        "Run training or evaluation to populate real artifacts:\n"
        "```bash\n"
        "python scripts/train_bc_ppo.py --config configs/agents/ppo.yaml "
        "--reward-config configs/rewards/ppo_safety_balanced.yaml\n"
        "```"
    )


def _render_overview(runs: list[dict[str, Any]]) -> None:
    st.subheader("Overview")
    if not runs:
        _render_empty_state("No experiment runs found under the configured runs directory.")
        return

    training_runs = [r for r in runs if r["summary"]]
    completed = [r for r in training_runs if r["summary"].get("status") == "completed"]
    best_scores = [
        _to_float((r["summary"].get("best_checkpoint") or {}).get("val_score"))
        for r in training_runs
    ]
    valid_scores = [s for s in best_scores if s is not None]
    top_score = f"{max(valid_scores):.4f}" if valid_scores else "—"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Discovered Runs", len(runs))
    c2.metric("Training Runs", len(training_runs))
    c3.metric("Completed", len(completed))
    c4.metric("Top Val Score", top_score)

    latest = training_runs[0] if training_runs else runs[0]
    st.markdown(f"**Latest Run:** `{latest['run_id']}`")
    if latest["summary"]:
        st.json(latest["summary"])
    elif latest["eval_summary"]:
        st.json(latest["eval_summary"])


def _render_experiment_history(runs: list[dict[str, Any]]) -> None:
    st.subheader("Experiment History")
    if not runs:
        _render_empty_state("No experiment history available yet.")
        return

    table_rows: list[dict[str, Any]] = []
    for run in runs:
        summary = run["summary"]
        meta = run["metadata"]
        best = summary.get("best_checkpoint") or {}
        table_rows.append(
            {
                "run_id": run["run_id"],
                "status": summary.get("status") or meta.get("status") or "eval_only",
                "device": summary.get("device_used") or meta.get("device_used") or "—",
                "timesteps": summary.get("total_timesteps") or "—",
                "elapsed_s": summary.get("elapsed_seconds") or "—",
                "best_checkpoint": best.get("checkpoint") or "—",
                "best_val_score": (
                    best.get("val_score") if best.get("val_score") is not None else "—"
                ),
            }
        )
    st.dataframe(table_rows, use_container_width=True, hide_index=True)

    run_ids = [r["run_id"] for r in runs]
    selected_id = st.selectbox("Inspect Training Curve", run_ids, key="history_run_select")
    selected = next(r for r in runs if r["run_id"] == selected_id)
    train_rows = selected["train_rows"]
    if not train_rows:
        st.info(f"`{selected_id}` has no `training_metrics.csv` rows.")
        return

    episodes = list(range(1, len(train_rows) + 1))
    rewards = [_to_float(row.get("episode_reward")) for row in train_rows]
    if any(v is not None for v in rewards):
        fig = go.Figure(
            go.Scatter(
                x=episodes,
                y=rewards,
                mode="lines",
                name="Episode Reward",
                line={"color": "#38BDF8"},
            )
        )
        st.plotly_chart(
            _plotly_dark_layout(fig, f"Episode Reward — {selected_id}", "Episode", "Reward"),
            use_container_width=True,
        )


def _render_evaluation_comparison(runs: list[dict[str, Any]]) -> None:
    st.subheader("Evaluation Comparison")
    sweep_runs = [r for r in runs if r["eval_rows"]]
    eval_only = [r for r in runs if r["eval_summary"]]

    if not sweep_runs and not eval_only:
        _render_empty_state("No `evaluation_metrics.csv` or `summary.json` files found yet.")
        return

    if sweep_runs:
        selected_id = st.selectbox(
            "Checkpoint Sweep Run",
            [r["run_id"] for r in sweep_runs],
            key="eval_run_select",
        )
        selected = next(r for r in sweep_runs if r["run_id"] == selected_id)
        rows = selected["eval_rows"]
        st.dataframe(rows, use_container_width=True, hide_index=True)

        labels = [
        row.get("checkpoint") or f"step_{row.get('timesteps', i)}"
        for i, row in enumerate(rows)
    ]
        scores = [_to_float(row.get("val_score")) or 0.0 for row in rows]
        colors = [
            "#22C55E" if str(row.get("is_selected", "")).lower() == "true" else "#38BDF8"
            for row in rows
        ]
        fig = go.Figure(
            go.Bar(x=labels, y=scores, marker_color=colors, name="val_score")
        )
        st.plotly_chart(
            _plotly_dark_layout(
                fig,
                f"Validation Score by Checkpoint — {selected_id}",
                "Checkpoint",
                "val_score",
            ),
            use_container_width=True,
        )

    if eval_only:
        st.markdown("**Standalone Evaluation Summaries (`summary.json`)**")
        for run in eval_only:
            with st.expander(run["run_id"]):
                st.json(run["eval_summary"])


def _render_safety_metrics(runs: list[dict[str, Any]]) -> None:
    st.subheader("Safety Metrics")
    sweep_runs = [r for r in runs if r["eval_rows"]]
    if not sweep_runs:
        _render_empty_state("No checkpoint safety evaluation metrics available yet.")
        return

    selected_id = st.selectbox(
        "Safety Breakdown Run",
        [r["run_id"] for r in sweep_runs],
        key="safety_run_select",
    )
    selected = next(r for r in sweep_runs if r["run_id"] == selected_id)
    rows = selected["eval_rows"]
    labels = [
        row.get("checkpoint") or f"step_{row.get('timesteps', i)}"
        for i, row in enumerate(rows)
    ]

    fig = go.Figure()
    for metric, color in (
        ("arrival_rate", "#22C55E"),
        ("route_completion", "#38BDF8"),
        ("collision_rate", "#EF4444"),
        ("off_road_rate", "#F59E0B"),
    ):
        vals = [_to_float(row.get(metric)) for row in rows]
        if any(v is not None for v in vals):
            fig.add_trace(
                go.Bar(
                    x=labels,
                    y=[v or 0.0 for v in vals],
                    name=metric,
                    marker_color=color,
                )
            )
    fig.update_layout(barmode="group")
    st.plotly_chart(
        _plotly_dark_layout(fig, f"Safety & Driving Rates — {selected_id}", "Checkpoint", "Rate"),
        use_container_width=True,
    )


def _render_system_diagnostics() -> None:
    st.subheader("System Diagnostics")
    diag = collect_diagnostics()
    data = diag.model_dump()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Python", str(data.get("python_version", "—")))
    c2.metric("CPU Cores", str(data.get("cpu_count", "—")))
    c3.metric("CUDA Available", str(data.get("cuda_available", False)))
    c4.metric("GPU", str(data.get("gpu_name") or "CPU-only"))

    st.json(data)


def main() -> None:
    st.set_page_config(
        page_title="CrossSim-Drive Dashboard",
        page_icon="🚗",
        layout="wide",
    )
    st.markdown(_DARK_CSS, unsafe_allow_html=True)
    st.title("CrossSim-Drive (OpenDriveLab)")
    st.caption("Minimal dark-themed telemetry & evaluation viewer reading `experiments/ppo_runs/`.")

    with st.sidebar:
        runs_dir_str = st.text_input("Runs Directory", value=str(DEFAULT_RUNS_ROOT))
        page = st.radio(
            "Navigation",
            [
                "Overview",
                "Experiment History",
                "Evaluation Comparison",
                "Safety Metrics",
                "System Diagnostics",
            ],
        )

    runs = discover_runs(Path(runs_dir_str))

    if page == "Overview":
        _render_overview(runs)
    elif page == "Experiment History":
        _render_experiment_history(runs)
    elif page == "Evaluation Comparison":
        _render_evaluation_comparison(runs)
    elif page == "Safety Metrics":
        _render_safety_metrics(runs)
    else:
        _render_system_diagnostics()


if __name__ == "__main__":
    main()
