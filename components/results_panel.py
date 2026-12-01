import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from core.assumptions.parallel_trends import pre_trend_series
from core.results.models import CausalImpactResult, DiDResult

OBSERVED_COLOR = "#1f77b4"
COUNTERFACTUAL_COLOR = "#d62728"
EFFECT_COLOR = "#2ca02c"
INTERVENTION_COLOR = "#555555"
HOLDOUT_COLOR = "#999999"
CI_ALPHA = 0.2

# Required tfcausalimpact inference columns, keyed by the chart that needs them.
_REQUIRED_COLUMNS = {
    "actual_vs_predicted": ["complete_preds_means", "complete_preds_lower", "complete_preds_upper"],
    "pointwise_effect": ["point_effects_means", "point_effects_lower", "point_effects_upper"],
    "cumulative_effect": ["post_cum_effects_means", "post_cum_effects_lower", "post_cum_effects_upper"],
}


def render(result: CausalImpactResult) -> None:
    st.subheader("Results")

    _render_overview(result)
    _render_report(result.report)
    _render_actual_vs_predicted(result)
    _render_pointwise_effect(result)
    _render_cumulative_effect(result)
    _render_summary_table(result.summary)
    _render_download(result)


def _render_report(report: str) -> None:
    st.markdown("#### Interpretation")
    st.info(report)


def _fmt(value: float) -> str:
    return f"{value:,.2f}"


def _fmt_interval(lower: float, upper: float, pct: bool = False) -> str:
    lo, hi = sorted((lower, upper))
    if pct:
        return f"[{lo * 100:+.1f}%, {hi * 100:+.1f}%]"
    return f"[{_fmt(lo)}, {_fmt(hi)}]"


def _render_overview(result: CausalImpactResult) -> None:
    """
    Fixed-format overview of the key numbers, identical in layout for every run so
    results can be compared side by side — the prose report below buries them.
    """
    summary = result.summary_data
    if summary is None:
        return

    st.markdown("#### Overview")

    post_start, post_end = result.post_period
    n_held_out = result.n_post_periods - result.n_analyzed_periods
    context = (
        f"Post-period {post_start.date()} to {post_end.date()} · "
        f"{result.n_analyzed_periods} of {result.n_post_periods} periods analyzed"
    )
    if n_held_out:
        context += f" ({n_held_out} held out)"
    if result.p_value is not None:
        context += f" · p = {result.p_value:.3f}"
    st.markdown(context)

    ci = _ci_label(result.alpha)
    rows = {}
    for label, col in (("Average per period", "average"), ("Total", "cumulative")):
        s = summary[col]
        rows[label] = {
            "Actual": _fmt(s["actual"]),
            "Predicted": _fmt(s["predicted"]),
            f"Predicted ({ci})": _fmt_interval(s["predicted_lower"], s["predicted_upper"]),
            "Effect": _fmt(s["abs_effect"]),
            f"Effect ({ci})": _fmt_interval(s["abs_effect_lower"], s["abs_effect_upper"]),
            "Relative effect": f"{s['rel_effect'] * 100:+.1f}%",
            f"Relative effect ({ci})": _fmt_interval(s["rel_effect_lower"], s["rel_effect_upper"], pct=True),
        }
    st.table(pd.DataFrame(rows))

    if n_held_out:
        st.caption(
            "Held-out periods are excluded from every number above, the report and the "
            "p-value. Totals cover the analyzed periods only — compare totals between runs "
            "only when they analyze the same number of periods; otherwise compare averages."
        )


def _missing_columns(inferences, chart_key: str) -> list[str]:
    return [col for col in _REQUIRED_COLUMNS[chart_key] if col not in inferences.columns]


def _ci_label(alpha: float) -> str:
    return f"{round((1 - alpha) * 100)}% credible interval"


def _new_axes(figsize: tuple[float, float]):
    fig, ax = plt.subplots(figsize=figsize)
    return fig, ax


def _finish_axes(fig, ax, intervention_date, holdout_span=None) -> None:
    if holdout_span:
        ax.axvspan(
            holdout_span[0], holdout_span[1],
            color=HOLDOUT_COLOR, alpha=0.15, linewidth=0, label="Holdout (excluded)",
        )
    ax.axvline(
        intervention_date,
        color=INTERVENTION_COLOR,
        linestyle="--",
        linewidth=1.5,
        label="Intervention date",
    )
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()


def _render_actual_vs_predicted(result: CausalImpactResult) -> None:
    st.markdown("#### Actual vs. counterfactual")

    inferences = result.inferences
    intervention_date = result.post_period[0]

    missing = _missing_columns(inferences, "actual_vs_predicted")
    if missing:
        st.warning(f"Can't render this chart — missing expected columns: {', '.join(missing)}.")
        return

    fig, ax = _new_axes((10, 4.5))

    ax.plot(
        result.observed.index, result.observed,
        color=OBSERVED_COLOR, linewidth=1.6, label="Observed",
    )
    ax.plot(
        inferences.index, inferences["complete_preds_means"],
        color=COUNTERFACTUAL_COLOR, linewidth=1.6, linestyle="--", label="Counterfactual",
    )
    ax.fill_between(
        inferences.index,
        inferences["complete_preds_lower"],
        inferences["complete_preds_upper"],
        color=COUNTERFACTUAL_COLOR, alpha=CI_ALPHA, linewidth=0,
        label=_ci_label(result.alpha),
    )

    ax.set_ylabel("Value")
    _finish_axes(fig, ax, intervention_date, result.holdout_span)
    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        f"Intervention occurred at {intervention_date.date()} (dashed grey line). "
        "The dashed red line is the model's counterfactual prediction, with its "
        "credible interval shaded; a persistent gap from the observed (blue) line "
        "after the intervention indicates an effect."
    )


def _render_pointwise_effect(result: CausalImpactResult) -> None:
    st.markdown("#### Pointwise effect")

    inferences = result.inferences
    intervention_date = result.post_period[0]

    missing = _missing_columns(inferences, "pointwise_effect")
    if missing:
        st.warning(f"Can't render this chart — missing expected columns: {', '.join(missing)}.")
        return

    post = inferences[inferences.index >= intervention_date]

    fig, ax = _new_axes((10, 3.5))

    ax.axhline(0, color="black", linewidth=0.9, alpha=0.6, label="No effect")
    ax.plot(post.index, post["point_effects_means"], color=EFFECT_COLOR, linewidth=1.6, label="Effect")
    ax.fill_between(
        post.index, post["point_effects_lower"], post["point_effects_upper"],
        color=EFFECT_COLOR, alpha=CI_ALPHA, linewidth=0,
        label=_ci_label(result.alpha),
    )

    ax.set_ylabel("Effect")
    _finish_axes(fig, ax, intervention_date, result.holdout_span)
    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "Estimated effect at each point in the post-period (observed minus counterfactual). "
        "If the shaded credible interval stays clear of the black zero line, the effect "
        "at that point is unlikely to be due to chance."
    )


def _render_cumulative_effect(result: CausalImpactResult) -> None:
    st.markdown("#### Cumulative effect")

    inferences = result.inferences
    intervention_date = result.post_period[0]

    missing = _missing_columns(inferences, "cumulative_effect")
    if missing:
        st.warning(f"Can't render this chart — missing expected columns: {', '.join(missing)}.")
        return

    post = inferences[inferences.index >= intervention_date]

    fig, ax = _new_axes((10, 3.5))

    ax.axhline(0, color="black", linewidth=0.9, alpha=0.6, label="No effect")
    ax.plot(
        post.index, post["post_cum_effects_means"],
        color=EFFECT_COLOR, linewidth=1.6, label="Cumulative effect",
    )
    ax.fill_between(
        post.index, post["post_cum_effects_lower"], post["post_cum_effects_upper"],
        color=EFFECT_COLOR, alpha=CI_ALPHA, linewidth=0,
        label=_ci_label(result.alpha),
    )

    ax.set_ylabel("Cumulative effect")
    _finish_axes(fig, ax, intervention_date, result.holdout_span)
    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "Running total of the estimated effect since the intervention — the most "
        "practical number for reporting total impact over the post-period."
    )


def _render_summary_table(summary: str) -> None:
    with st.expander("Statistical summary"):
        cleaned = "\n".join(
            line for line in summary.splitlines()
            if "print(impact.summary" not in line
        ).strip()
        st.markdown(f"```\n{cleaned}\n```")


DID_TREATED_COLOR = "#1f77b4"
DID_CONTROL_COLOR = "#d62728"
DID_COUNTERFACTUAL_COLOR = "#555555"


def render_did(result: DiDResult, panel: pd.DataFrame) -> None:
    st.subheader("Results")

    _render_did_report(result.report)
    _render_did_headline_metric(result)
    _render_pre_trends_chart(panel)
    _render_did_diagram(result)
    _render_did_summary_table(result.summary)
    _render_did_download(panel)


def _render_did_report(report: str) -> None:
    st.markdown("#### Interpretation")
    st.info(report)


def _render_did_headline_metric(result: DiDResult) -> None:
    ci_label = f"{round((1 - result.alpha) * 100)}%"
    col1, col2 = st.columns(2)
    col1.metric("Effect estimate (ATT)", f"{result.att:,.2f}")
    col2.metric(f"{ci_label} CI", f"[{result.conf_int[0]:,.2f}, {result.conf_int[1]:,.2f}]")
    if not result.clustered:
        st.caption(
            "Standard errors are heteroskedasticity-robust, not cluster-robust — "
            "at least one group contains only a single unit."
        )


def _render_pre_trends_chart(panel: pd.DataFrame) -> None:
    st.markdown("#### Pre-period trends")

    trends = pre_trend_series(panel)
    if trends.empty:
        st.warning("Not enough pre-period data to plot trends.")
        return

    fig, ax = _new_axes((10, 4))
    for group_value, label, color in ((1, "Treated", DID_TREATED_COLOR), (0, "Control", DID_CONTROL_COLOR)):
        series = trends[trends["group"] == group_value]
        ax.plot(series["time"], series["outcome"], color=color, marker="o", linewidth=1.6, label=label)

    ax.set_ylabel("Value")
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "Treated and control group means over the pre-period. Roughly parallel lines support "
        "the parallel trends assumption; diverging lines suggest the DiD estimate may be biased."
    )


def _render_did_diagram(result: DiDResult) -> None:
    st.markdown("#### The 2×2 comparison")

    means = result.group_period_means
    if "treated" not in means.index or "control" not in means.index or not {"pre", "post"} <= set(means.columns):
        st.warning("Can't render this chart — missing treated/control group means for pre/post.")
        return

    treated_pre, treated_post = means.loc["treated", "pre"], means.loc["treated", "post"]
    control_pre, control_post = means.loc["control", "pre"], means.loc["control", "post"]
    counterfactual_post = treated_pre + (control_post - control_pre)

    x = [0, 1]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(x, [treated_pre, treated_post], color=DID_TREATED_COLOR, marker="o", linewidth=1.8, label="Treated")
    ax.plot(x, [control_pre, control_post], color=DID_CONTROL_COLOR, marker="o", linewidth=1.8, label="Control")
    ax.plot(
        x, [treated_pre, counterfactual_post],
        color=DID_COUNTERFACTUAL_COLOR, marker="o", linestyle="--", linewidth=1.6,
        label="Counterfactual",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(["Pre", "Post"])
    ax.set_ylabel("Value")
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "The dashed grey line projects the treated group's pre-period level forward using the "
        "control group's change — the counterfactual. The gap between it and the treated "
        "group's actual post-period value (solid blue) is the DiD effect estimate."
    )


def _render_did_summary_table(summary: str) -> None:
    with st.expander("Statistical summary"):
        st.markdown(f"```\n{summary}\n```")


def _render_did_download(panel: pd.DataFrame) -> None:
    st.download_button(
        "Download panel data as CSV",
        data=panel.to_csv(index=False).encode("utf-8"),
        file_name="diff_in_diff_panel.csv",
        mime="text/csv",
    )


def _render_download(result: CausalImpactResult) -> None:
    export_cols = [
        col for col in (
            "complete_preds_means", "complete_preds_lower", "complete_preds_upper",
            "point_effects_means", "point_effects_lower", "point_effects_upper",
            "post_cum_effects_means", "post_cum_effects_lower", "post_cum_effects_upper",
        )
        if col in result.inferences.columns
    ]
    export_df = result.inferences[export_cols].copy()
    export_df.insert(0, "observed", result.observed)
    if result.holdout_mask is not None:
        export_df.insert(1, "holdout", result.holdout_mask.reindex(export_df.index, fill_value=False))

    st.download_button(
        "Download results as CSV",
        data=export_df.to_csv().encode("utf-8"),
        file_name="causal_impact_results.csv",
        mime="text/csv",
    )
