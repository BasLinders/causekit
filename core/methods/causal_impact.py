import pandas as pd
from causalimpact import CausalImpact

from core.results.models import CausalImpactResult


def run(
    df: pd.DataFrame,
    pre_period: list,
    post_period: list,
    alpha: float = 0.05,
    observed: pd.Series | None = None,
    holdout_mask: pd.Series | None = None,
    holdout_span: tuple[pd.Timestamp, pd.Timestamp] | None = None,
) -> CausalImpactResult:
    """
    Fit a CausalImpact model on the prepared DataFrame.

    df must be datetime-indexed with the response column first
    and any covariates in subsequent columns — use wrangler.shape_for_model()
    to prepare the input. Held-out periods should already be blanked (NaN) in the
    response column via wrangler.apply_holdout(); pass the unblanked response as
    `observed` so charts still show the actual values there.
    """
    ci = CausalImpact(df, pre_period, post_period, alpha=alpha)

    # tfcausalimpact drops NaN post-period rows from its inferences entirely; reindex
    # so held-out periods show up as gaps in the charts instead of being bridged.
    inferences = ci.inferences.reindex(ci.inferences.index.union(df.index))

    post_response = df.loc[post_period[0]:post_period[1]].iloc[:, 0]

    return CausalImpactResult(
        inferences=inferences,
        observed=observed if observed is not None else df.iloc[:, 0],
        pre_period=pre_period,
        post_period=post_period,
        summary=ci.summary(),
        report=ci.summary(output="report"),
        alpha=alpha,
        holdout_mask=holdout_mask if holdout_mask is not None and holdout_mask.any() else None,
        holdout_span=holdout_span,
        summary_data=ci.summary_data,
        p_value=float(ci.p_value),
        n_post_periods=len(post_response),
        n_analyzed_periods=int(post_response.notna().sum()),
    )
