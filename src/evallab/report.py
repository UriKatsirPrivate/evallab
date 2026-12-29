"""XSS-safe HTML and Markdown report generators for evallab."""

from __future__ import annotations

import html

from evallab._utils import sanitize_terminal_text
from evallab.schemas import CalibrationReport, GateReport

_BASE_HTML_CSS = (
    "body{font-family:system-ui,-apple-system,sans-serif;max-width:960px;"
    "margin:2rem auto;padding:0 1rem;color:#111827}"
    ".badge{display:inline-block;padding:.25rem .75rem;border-radius:999px;color:#fff;font-weight:700}"
    ".card{border:1px solid #e5e7eb;border-radius:8px;padding:.75rem}"
    "th{background:#f9fafb}"
)


def _e(value: object) -> str:
    """Escape every dynamic value before interpolating into HTML."""
    return html.escape(str(value), quote=True)


def _md(value: object) -> str:
    """Strip terminal control/ANSI codes and escape untrusted values for Markdown tables/bullets."""
    s = sanitize_terminal_text(str(value)).replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    for ch, repl in (
        ("\\", "\\\\"),
        ("|", "\\|"),
        ("`", "\\`"),
        ("<", "&lt;"),
        (">", "&gt;"),
        ("[", "\\["),
        ("]", "\\]"),
    ):
        s = s.replace(ch, repl)
    return s


def _wrap_html_page(title: str, body: str, *, extra_css: str = "") -> str:
    """Wrap rendered HTML body in a self-contained CSP-hardened document."""
    return (
        '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\';">\n'
        f"<title>{_e(title)}</title>\n"
        f"<style>{_BASE_HTML_CSS}{extra_css}</style>\n"
        "</head>\n<body>\n"
        f"{body}"
        "</body>\n</html>\n"
    )


def _fmt_latency_pair(base_ms: float | None, cand_ms: float | None) -> str:
    if base_ms is None and cand_ms is None:
        return "—"
    b_txt = f"{base_ms:.0f}ms" if base_ms is not None else "n/a"
    c_txt = f"{cand_ms:.0f}ms" if cand_ms is not None else "n/a"
    if base_ms and cand_ms is not None:
        pct = (cand_ms - base_ms) / base_ms
        return f"{b_txt} → {c_txt} ({pct:+.1%})"
    return f"{b_txt} → {c_txt}"


def _fmt_latency_summary(report: GateReport) -> str:
    if report.baseline_mean_latency_ms is None or report.candidate_mean_latency_ms is None:
        return "n/a"
    ratio = (
        f" ({report.latency_delta_ratio:+.1%})"
        if report.latency_delta_ratio is not None
        else ""
    )
    p95 = ""
    if report.baseline_p95_latency_ms is not None and report.candidate_p95_latency_ms is not None:
        p95 = (
            f"; p95 {report.baseline_p95_latency_ms:.0f}ms → "
            f"{report.candidate_p95_latency_ms:.0f}ms"
        )
    return (
        f"mean {report.baseline_mean_latency_ms:.0f}ms → "
        f"{report.candidate_mean_latency_ms:.0f}ms{ratio}{p95}"
    )


def render_gate_markdown(report: GateReport) -> str:
    """Render a GateReport as ANSI- and Markdown-escaped GitHub-flavored Markdown."""
    lines = [
        f"# evallab Regression Gate — {report.verdict}",
        "",
        f"- **Cases / Clusters:** {report.case_count} / {report.cluster_count}",
        f"- **Baseline → Candidate:** {report.baseline_pass_rate:.1%} → {report.candidate_pass_rate:.1%} "
        f"(Δ {report.delta_pass_rate:+.1%}, 95% cluster CI [{report.ci_low:+.1%}, {report.ci_high:+.1%}])",
        f"- **Exact McNemar:** {report.mcnemar_b_improved} improved / {report.mcnemar_c_regressed} regressed "
        f"(p={report.mcnemar_p_value:.4f})",
        f"- **Stability (`pass@k` / `pass^k`):** "
        f"base {report.baseline_pass_at_k:.1%}/{report.baseline_pass_all_k:.1%} → "
        f"cand {report.candidate_pass_at_k:.1%}/{report.candidate_pass_all_k:.1%}",
        f"- **Hard invariant failures / Receipt vetoes:** "
        f"{report.candidate_hard_invariant_failures} / {report.candidate_receipt_vetoes}",
        f"- **Schema / Tool-call breakages:** "
        f"{report.schema_breakage_count} / {report.tool_call_breakage_count}",
        f"- **Latency:** {_fmt_latency_summary(report)}",
        "",
        "## Reasons",
    ]
    lines.extend(f"- {_md(r)}" for r in report.reasons)
    if report.schema_breakages:
        lines.extend(
            [
                "",
                "## Schema Breakage Diff",
                "",
                "| Case | Group | Base Valid JSON | Cand Valid JSON | New Schema Violations |",
                "|---|---|---:|---:|---|",
            ]
        )
        for sb in report.schema_breakages:
            viols = ", ".join(_md(v) for v in sb.new_schema_violations) if sb.new_schema_violations else "—"
            lines.append(
                f"| `{_md(sb.case_id)}` | `{_md(sb.group_id)}` | {sb.baseline_valid_json_rate:.0%} | "
                f"{sb.candidate_valid_json_rate:.0%} | {viols} |"
            )
    if report.tool_call_breakages:
        lines.extend(
            [
                "",
                "## Tool-Call Breakage Diff",
                "",
                "| Case | Group | Dropped Tools | Missing Required | Forbidden Called | Failed Tools |",
                "|---|---|---|---|---|---|",
            ]
        )
        for tb in report.tool_call_breakages:
            dropped = ", ".join(_md(t) for t in tb.dropped_tools) if tb.dropped_tools else "—"
            missing = ", ".join(_md(t) for t in tb.missing_required_tools) if tb.missing_required_tools else "—"
            forbid = ", ".join(_md(t) for t in tb.forbidden_tools_called) if tb.forbidden_tools_called else "—"
            failed = ", ".join(_md(t) for t in tb.failed_tools) if tb.failed_tools else "—"
            lines.append(
                f"| `{_md(tb.case_id)}` | `{_md(tb.group_id)}` | {dropped} | {missing} | {forbid} | {failed} |"
            )
    lines.extend(
        [
            "",
            "## Case Breakdown",
            "",
            "| Case | Group | Base | Cand | Latency | Direction | Violations |",
            "|---|---|---:|---:|---|---|---|",
        ]
    )
    for c in report.cases:
        viols = ", ".join(_md(v) for v in c.candidate_violations) if c.candidate_violations else "—"
        lat = _fmt_latency_pair(c.baseline_mean_latency_ms, c.candidate_mean_latency_ms)
        lines.append(
            f"| `{_md(c.case_id)}` | `{_md(c.group_id)}` | {c.baseline_pass_rate:.0%} | "
            f"{c.candidate_pass_rate:.0%} | {lat} | {c.direction} | {viols} |"
        )
    return "\n".join(lines) + "\n"


def render_gate_html(report: GateReport) -> str:
    """Render a GateReport as a self-contained HTML document with CSP and HTML escaping."""
    badge_bg = "#166534" if report.verdict == "SHIP" else "#991b1b"
    reason_items = "".join(f"<li>{_e(r)}</li>" for r in report.reasons)
    rows = "".join(
        "<tr>"
        f"<td><code>{_e(c.case_id)}</code></td>"
        f"<td><code>{_e(c.group_id)}</code></td>"
        f"<td>{_e(f'{c.baseline_pass_rate:.0%}')}</td>"
        f"<td>{_e(f'{c.candidate_pass_rate:.0%}')}</td>"
        f"<td>{_e(_fmt_latency_pair(c.baseline_mean_latency_ms, c.candidate_mean_latency_ms))}</td>"
        f"<td>{_e(c.direction)}</td>"
        f"<td>{_e(', '.join(c.candidate_violations) if c.candidate_violations else '—')}</td>"
        "</tr>"
        for c in report.cases
    )
    schema_section = ""
    if report.schema_breakages:
        s_rows = "".join(
            "<tr>"
            f"<td><code>{_e(sb.case_id)}</code></td>"
            f"<td><code>{_e(sb.group_id)}</code></td>"
            f"<td>{_e(f'{sb.baseline_valid_json_rate:.0%}')}</td>"
            f"<td>{_e(f'{sb.candidate_valid_json_rate:.0%}')}</td>"
            f"<td>{_e(', '.join(sb.new_schema_violations) if sb.new_schema_violations else '—')}</td>"
            "</tr>"
            for sb in report.schema_breakages
        )
        schema_section = (
            "<h2>Schema Breakage Diff</h2><table><thead><tr>"
            "<th>Case</th><th>Group</th><th>Base Valid JSON</th><th>Cand Valid JSON</th><th>New Schema Violations</th>"
            f"</tr></thead><tbody>{s_rows}</tbody></table>\n"
        )

    tool_section = ""
    if report.tool_call_breakages:
        t_rows = "".join(
            "<tr>"
            f"<td><code>{_e(tb.case_id)}</code></td>"
            f"<td><code>{_e(tb.group_id)}</code></td>"
            f"<td>{_e(', '.join(tb.dropped_tools) if tb.dropped_tools else '—')}</td>"
            f"<td>{_e(', '.join(tb.missing_required_tools) if tb.missing_required_tools else '—')}</td>"
            f"<td>{_e(', '.join(tb.forbidden_tools_called) if tb.forbidden_tools_called else '—')}</td>"
            f"<td>{_e(', '.join(tb.failed_tools) if tb.failed_tools else '—')}</td>"
            "</tr>"
            for tb in report.tool_call_breakages
        )
        tool_section = (
            "<h2>Tool-Call Breakage Diff</h2><table><thead><tr>"
            "<th>Case</th><th>Group</th><th>Dropped Tools</th><th>Missing Required</th><th>Forbidden Called</th><th>Failed Tools</th>"
            f"</tr></thead><tbody>{t_rows}</tbody></table>\n"
        )

    extra_css = (
        ".grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:.75rem;margin:1rem 0}"
        "table{width:100%;border-collapse:collapse;margin-top:1rem}"
        "th,td{border-bottom:1px solid #e5e7eb;padding:.5rem;text-align:left}"
    )
    body = (
        f'<h1>evallab Regression Gate <span class="badge" style="background:{badge_bg}">{_e(report.verdict)}</span></h1>\n'
        '<div class="grid">'
        f'<div class="card"><strong>Pass Rate</strong><div>{_e(f"{report.baseline_pass_rate:.1%} → {report.candidate_pass_rate:.1%}")}</div></div>'
        f'<div class="card"><strong>Delta (Cluster CI)</strong><div>{_e(f"{report.delta_pass_rate:+.1%} [{report.ci_low:+.1%}, {report.ci_high:+.1%}]")}</div></div>'
        f'<div class="card"><strong>Exact McNemar</strong><div>{_e(f"{report.mcnemar_b_improved}↑ / {report.mcnemar_c_regressed}↓ (p={report.mcnemar_p_value:.4f})")}</div></div>'
        f'<div class="card"><strong>Hard / Receipt Vetoes</strong><div>{_e(f"{report.candidate_hard_invariant_failures} / {report.candidate_receipt_vetoes}")}</div></div>'
        f'<div class="card"><strong>Schema / Tool Breakages</strong><div>{_e(f"{report.schema_breakage_count} / {report.tool_call_breakage_count}")}</div></div>'
        f'<div class="card"><strong>Latency (mean / p95)</strong><div>{_e(_fmt_latency_summary(report))}</div></div>'
        "</div>\n"
        f"<h2>Reasons</h2><ul>{reason_items}</ul>\n"
        f"{schema_section}"
        f"{tool_section}"
        "<h2>Case Breakdown</h2><table><thead><tr>"
        "<th>Case</th><th>Group</th><th>Base</th><th>Cand</th><th>Latency</th><th>Direction</th><th>Violations</th>"
        f"</tr></thead><tbody>{rows}</tbody></table>\n"
    )
    return _wrap_html_page(f"evallab Gate — {report.verdict}", body, extra_css=extra_css)


def render_calibration_markdown(report: CalibrationReport) -> str:
    """Render a CalibrationReport as ANSI- and Markdown-escaped GitHub-flavored Markdown."""
    status = "CALIBRATED" if report.calibrated else "UNCALIBRATED"
    rg = f"{report.rogan_gladen_pass_rate:.1%}" if report.rogan_gladen_pass_rate is not None else "n/a"
    ece = f"{report.ece:.3f}" if report.ece is not None else "n/a"
    pos = (
        f"{report.position_flip_rate:.1%} ({report.position_probe_count} probes)"
        if report.position_flip_rate is not None
        else "n/a"
    )
    verb = (
        f"{report.verbosity_bias_ratio:.2f}× "
        f"(FP {report.verbosity_fp_mean_tokens:.0f} vs TN {report.verbosity_tn_mean_tokens:.0f} tok)"
        if report.verbosity_bias_ratio is not None
        and report.verbosity_fp_mean_tokens is not None
        and report.verbosity_tn_mean_tokens is not None
        else "n/a"
    )
    lines = [
        f"# evallab Judge Calibration — {status}",
        "",
        f"- **Judge:** `{_md(report.judge_model)}` ({report.sample_count} human-labeled samples)",
        f"- **Cohen's κ / Agreement:** {report.cohens_kappa:.3f} / {report.agreement_rate:.1%}",
        f"- **Confusion Matrix:** TP={report.tp}, FP={report.fp}, TN={report.tn}, FN={report.fn} "
        f"(FPR={report.fpr:.1%}, FNR={report.fnr:.1%})",
        f"- **Pass Rate (Human / Raw Judge / Rogan–Gladen):** "
        f"{report.human_pass_rate:.1%} / {report.raw_judge_pass_rate:.1%} / {rg}",
        f"- **ECE:** {ece}",
        f"- **Position-Bias Flip Rate:** {pos}",
        f"- **Verbosity Bias (FP vs TN tokens):** {verb}",
        "",
        "## Verdict Reasons",
    ]
    lines.extend(f"- {_md(r)}" for r in report.reasons)
    return "\n".join(lines) + "\n"


def render_calibration_html(report: CalibrationReport) -> str:
    """Render a CalibrationReport as a self-contained HTML document with CSP and HTML escaping."""
    status = "CALIBRATED" if report.calibrated else "UNCALIBRATED"
    badge_bg = "#166534" if report.calibrated else "#991b1b"
    rg = f"{report.rogan_gladen_pass_rate:.1%}" if report.rogan_gladen_pass_rate is not None else "n/a"
    ece = f"{report.ece:.3f}" if report.ece is not None else "n/a"
    pos = f"{report.position_flip_rate:.1%}" if report.position_flip_rate is not None else "n/a"
    verb = f"{report.verbosity_bias_ratio:.2f}×" if report.verbosity_bias_ratio is not None else "n/a"
    reason_items = "".join(f"<li>{_e(r)}</li>" for r in report.reasons)
    extra_css = (
        ".grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:.75rem;margin:1rem 0}"
        "table{border-collapse:collapse;margin-top:1rem}"
        "th,td{border:1px solid #e5e7eb;padding:.5rem .9rem;text-align:center}"
    )
    body = (
        f'<h1>evallab Judge Calibration <span class="badge" style="background:{badge_bg}">{_e(status)}</span></h1>\n'
        f"<p><strong>Judge:</strong> <code>{_e(report.judge_model)}</code> · <strong>Samples:</strong> {_e(report.sample_count)}</p>\n"
        '<div class="grid">'
        f'<div class="card"><strong>Cohen\'s κ</strong><div>{_e(f"{report.cohens_kappa:.3f}")}</div></div>'
        f'<div class="card"><strong>FPR / FNR</strong><div>{_e(f"{report.fpr:.1%} / {report.fnr:.1%}")}</div></div>'
        f'<div class="card"><strong>Human / Raw / R-G Rate</strong><div>{_e(f"{report.human_pass_rate:.1%} / {report.raw_judge_pass_rate:.1%} / {rg}")}</div></div>'
        f'<div class="card"><strong>ECE / Pos Flip / Verbosity</strong><div>{_e(f"{ece} / {pos} / {verb}")}</div></div>'
        "</div>\n"
        "<h2>Confusion Matrix</h2><table><thead><tr><th></th><th>Judge PASS</th><th>Judge FAIL</th></tr></thead>"
        f"<tbody><tr><th>Human PASS</th><td>{_e(report.tp)}</td><td>{_e(report.fn)}</td></tr>"
        f"<tr><th>Human FAIL</th><td>{_e(report.fp)}</td><td>{_e(report.tn)}</td></tr></tbody></table>\n"
        f"<h2>Reasons</h2><ul>{reason_items}</ul>\n"
    )
    return _wrap_html_page(f"evallab Calibration — {status}", body, extra_css=extra_css)
