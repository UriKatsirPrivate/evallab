"""LLM-judge calibration, confusion metrics, ECE, Rogan-Gladen, and bias probes."""

from __future__ import annotations

import math

from evallab.schemas import (
    CalibrationConfig,
    CalibrationReport,
    CalibrationSample,
    PairwiseFlipSample,
)


def cohens_kappa(tp: int, fp: int, tn: int, fn: int) -> float:
    """Compute binary Cohen's kappa with zero-denominator protection."""
    n = tp + fp + tn + fn
    if n == 0:
        return 0.0
    p_obs = (tp + tn) / n
    p_human_pos = (tp + fn) / n
    p_judge_pos = (tp + fp) / n
    p_exp = p_human_pos * p_judge_pos + (1.0 - p_human_pos) * (1.0 - p_judge_pos)
    if p_exp >= 1.0:
        return 1.0 if p_obs == 1.0 else 0.0
    return (p_obs - p_exp) / (1.0 - p_exp)


def rogan_gladen_adjusted_rate(
    raw_judge_rate: float,
    *,
    tpr: float,
    tnr: float,
) -> float | None:
    """Rogan-Gladen bias-corrected true pass rate: (p_raw + TNR - 1) / (TPR + TNR - 1).

    Returns None when TPR + TNR <= 1.0 (judge is no better than chance, so
    inversion is undefined). Clamps valid estimates to [0.0, 1.0].
    """
    denom = tpr + tnr - 1.0
    if denom <= 1e-9:
        return None
    adjusted = (raw_judge_rate + tnr - 1.0) / denom
    return max(0.0, min(1.0, adjusted))


def expected_calibration_error(
    probs_and_labels: list[tuple[float, bool]],
    *,
    n_bins: int = 10,
) -> float | None:
    """Compute Expected Calibration Error (ECE) over equal-width probability bins.

    Finite probabilities outside ``[0.0, 1.0]`` are clamped to the edge bins;
    non-finite probabilities or ``n_bins < 1`` raise ``ValueError``.
    """
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    if not probs_and_labels:
        return None
    n = len(probs_and_labels)
    bins: list[list[tuple[float, bool]]] = [[] for _ in range(n_bins)]
    for prob, label in probs_and_labels:
        if not math.isfinite(prob):
            raise ValueError(f"Probability must be finite, got {prob!r}")
        idx = min(n_bins - 1, max(0, int(prob * n_bins)))
        bins[idx].append((prob, label))

    ece = 0.0
    for bucket in bins:
        if not bucket:
            continue
        avg_conf = sum(p for p, _ in bucket) / len(bucket)
        avg_acc = sum(1.0 if y else 0.0 for _, y in bucket) / len(bucket)
        ece += (len(bucket) / n) * abs(avg_acc - avg_conf)
    return ece


def calibrate(
    samples: list[CalibrationSample],
    *,
    pairwise_flips: list[PairwiseFlipSample] | None = None,
    config: CalibrationConfig | None = None,
) -> CalibrationReport:
    """Audit an LLM judge against human ground truth and optional A/B flip probes.

    When a ground-truth class is absent (``tp + fn == 0`` or ``tn + fp == 0``),
    the corresponding TPR or TNR defaults to ``1.0`` (FNR/FPR ``0.0``). In pairwise
    probes, ties are excluded from the flip count while remaining in the denominator.
    """
    if not samples:
        raise ValueError("Calibration requires at least one human-labeled sample.")
    cfg = config or CalibrationConfig()

    tp = sum(1 for s in samples if s.human_pass and s.judge_pass)
    fp = sum(1 for s in samples if not s.human_pass and s.judge_pass)
    tn = sum(1 for s in samples if not s.human_pass and not s.judge_pass)
    fn = sum(1 for s in samples if s.human_pass and not s.judge_pass)

    n = len(samples)
    agreement = (tp + tn) / n
    kappa = cohens_kappa(tp, fp, tn, fn)

    tpr = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    tnr = tn / (tn + fp) if (tn + fp) > 0 else 1.0
    fpr = 1.0 - tnr
    fnr = 1.0 - tpr

    human_rate = (tp + fn) / n
    raw_judge_rate = (tp + fp) / n
    rg_rate = rogan_gladen_adjusted_rate(raw_judge_rate, tpr=tpr, tnr=tnr)

    probs = [
        (s.judge_probability, s.human_pass)
        for s in samples
        if s.judge_probability is not None
    ]
    ece = expected_calibration_error(probs, n_bins=cfg.ece_bins)

    pos_count = len(pairwise_flips or [])
    pos_flip_rate: float | None = None
    if pairwise_flips:
        flips = sum(1 for p in pairwise_flips if p.is_flip)
        pos_flip_rate = flips / pos_count

    fp_tokens = [
        s.output_tokens
        for s in samples
        if not s.human_pass and s.judge_pass and s.output_tokens is not None
    ]
    tn_tokens = [
        s.output_tokens
        for s in samples
        if not s.human_pass and not s.judge_pass and s.output_tokens is not None
    ]
    fp_mean = sum(fp_tokens) / len(fp_tokens) if fp_tokens else None
    tn_mean = sum(tn_tokens) / len(tn_tokens) if tn_tokens else None
    verbosity_ratio = (
        fp_mean / tn_mean if (fp_mean is not None and tn_mean and tn_mean > 0) else None
    )

    judge_models = sorted({s.judge_model for s in samples})
    judge_label = judge_models[0] if len(judge_models) == 1 else ", ".join(judge_models)

    reasons: list[str] = []
    if kappa < cfg.min_kappa:
        reasons.append(f"Cohen's kappa ({kappa:.3f}) below threshold ({cfg.min_kappa:.2f}).")
    if fpr > cfg.max_fpr:
        reasons.append(f"False-positive rate ({fpr:.1%}) exceeds limit ({cfg.max_fpr:.1%}).")
    if fnr > cfg.max_fnr:
        reasons.append(f"False-negative rate ({fnr:.1%}) exceeds limit ({cfg.max_fnr:.1%}).")
    if pos_flip_rate is not None and pos_flip_rate > cfg.max_position_flip_rate:
        reasons.append(
            f"Position-bias flip rate ({pos_flip_rate:.1%}) exceeds limit "
            f"({cfg.max_position_flip_rate:.1%})."
        )

    calibrated = not reasons
    if calibrated:
        reasons.append("Judge meets agreement, error-rate, and position-stability thresholds.")

    return CalibrationReport(
        calibrated=calibrated,
        reasons=reasons,
        judge_model=judge_label,
        sample_count=n,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        agreement_rate=round(agreement, 4),
        cohens_kappa=round(kappa, 4),
        tpr=round(tpr, 4),
        tnr=round(tnr, 4),
        fpr=round(fpr, 4),
        fnr=round(fnr, 4),
        human_pass_rate=round(human_rate, 4),
        raw_judge_pass_rate=round(raw_judge_rate, 4),
        rogan_gladen_pass_rate=round(rg_rate, 4) if rg_rate is not None else None,
        ece=round(ece, 4) if ece is not None else None,
        position_probe_count=pos_count,
        position_flip_rate=round(pos_flip_rate, 4) if pos_flip_rate is not None else None,
        verbosity_fp_mean_tokens=round(fp_mean, 1) if fp_mean is not None else None,
        verbosity_tn_mean_tokens=round(tn_mean, 1) if tn_mean is not None else None,
        verbosity_bias_ratio=round(verbosity_ratio, 2) if verbosity_ratio is not None else None,
    )
