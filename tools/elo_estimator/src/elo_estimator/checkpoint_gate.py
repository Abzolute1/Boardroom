from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

from .utils import json_dump


@dataclass(frozen=True)
class GateThresholds:
    max_overall_mae: float | None = None
    max_median_ae: float | None = None
    max_abs_bias: float | None = None
    max_overall_mae_regression: float = 0.0
    max_rmse_regression: float | None = None
    max_band_mae_regression: float = 20.0
    max_abs_band_bias: float | None = None
    min_band_count: int = 200
    fail_on_low_band_count: bool = False


def normalize_gate_report(report: dict[str, Any], metric_path: str = "overall") -> dict[str, Any]:
    if metric_path == "overall":
        if not isinstance(report.get("overall"), dict):
            raise ValueError("Gate report is missing required top-level 'overall' metrics")
        return report
    value: Any = report
    for part in metric_path.split("."):
        if isinstance(value, dict) and part in value:
            value = value[part]
        else:
            raise ValueError(f"Gate report is missing metric path: {metric_path}")
    if not isinstance(value, dict):
        raise ValueError(f"Gate metric path does not point to a metrics object: {metric_path}")
    normalized = dict(report)
    normalized["overall"] = value
    return normalized


def check_checkpoint_gate(
    candidate: dict[str, Any],
    baseline: dict[str, Any] | None = None,
    thresholds: GateThresholds | None = None,
) -> dict[str, Any]:
    thresholds = thresholds or GateThresholds()
    violations: list[str] = []
    warnings: list[str] = []

    _validate_report(candidate, "candidate")
    if baseline is not None:
        _validate_report(baseline, "baseline")

    candidate_overall = candidate["overall"]
    _check_absolute_metric(violations, candidate_overall, "mae", thresholds.max_overall_mae, "overall MAE")
    _check_absolute_metric(violations, candidate_overall, "median_ae", thresholds.max_median_ae, "median AE")
    _check_absolute_bias(violations, candidate_overall, thresholds.max_abs_bias, "overall bias")

    if baseline is not None:
        baseline_overall = baseline["overall"]
        _check_regression(
            violations,
            candidate_overall,
            baseline_overall,
            "mae",
            thresholds.max_overall_mae_regression,
            "overall MAE",
        )
        if thresholds.max_rmse_regression is not None:
            _check_regression(
                violations,
                candidate_overall,
                baseline_overall,
                "rmse",
                thresholds.max_rmse_regression,
                "overall RMSE",
            )
        _check_rating_bands(violations, warnings, candidate, baseline, thresholds)

    result = {
        "passed": not violations,
        "violations": violations,
        "warnings": warnings,
        "candidate": _compact_report(candidate),
        "baseline": _compact_report(baseline) if baseline is not None else None,
        "thresholds": {
            "max_overall_mae": thresholds.max_overall_mae,
            "max_median_ae": thresholds.max_median_ae,
            "max_abs_bias": thresholds.max_abs_bias,
            "max_overall_mae_regression": thresholds.max_overall_mae_regression,
            "max_rmse_regression": thresholds.max_rmse_regression,
            "max_band_mae_regression": thresholds.max_band_mae_regression,
            "max_abs_band_bias": thresholds.max_abs_band_bias,
            "min_band_count": thresholds.min_band_count,
            "fail_on_low_band_count": thresholds.fail_on_low_band_count,
        },
    }
    return result


def load_report(path: str | Path) -> dict[str, Any]:
    import json

    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Evaluation report must be a JSON object: {path}")
    return data


def write_gate_result(result: dict[str, Any], path: str | Path) -> None:
    json_dump(result, path)


def _check_absolute_metric(
    violations: list[str],
    metrics: dict[str, Any],
    key: str,
    limit: float | None,
    label: str,
) -> None:
    if limit is None:
        return
    value = _required_number(metrics, key)
    if value > limit:
        violations.append(f"{label} {value:.2f} exceeds limit {limit:.2f}")


def _check_absolute_bias(
    violations: list[str],
    metrics: dict[str, Any],
    limit: float | None,
    label: str,
) -> None:
    if limit is None:
        return
    value = _required_number(metrics, "bias")
    if abs(value) > limit:
        violations.append(f"{label} {value:.2f} exceeds absolute limit {limit:.2f}")


def _check_regression(
    violations: list[str],
    candidate: dict[str, Any],
    baseline: dict[str, Any],
    key: str,
    allowed: float,
    label: str,
) -> None:
    candidate_value = _required_number(candidate, key)
    baseline_value = _required_number(baseline, key)
    delta = candidate_value - baseline_value
    if delta > allowed:
        violations.append(
            f"{label} regressed by {delta:.2f}: candidate {candidate_value:.2f}, "
            f"baseline {baseline_value:.2f}, allowed {allowed:.2f}"
        )


def _check_rating_bands(
    violations: list[str],
    warnings: list[str],
    candidate: dict[str, Any],
    baseline: dict[str, Any],
    thresholds: GateThresholds,
) -> None:
    candidate_bands = candidate.get("by_rating_band", {}) or {}
    baseline_bands = baseline.get("by_rating_band", {}) or {}
    for band, candidate_metrics in sorted(candidate_bands.items()):
        baseline_metrics = baseline_bands.get(band)
        if not isinstance(candidate_metrics, dict) or not isinstance(baseline_metrics, dict):
            warnings.append(f"rating band {band} missing in candidate or baseline")
            continue

        candidate_count = int(candidate_metrics.get("count", 0))
        baseline_count = int(baseline_metrics.get("count", 0))
        if min(candidate_count, baseline_count) < thresholds.min_band_count:
            message = f"rating band {band} has low count: candidate {candidate_count}, baseline {baseline_count}"
            if thresholds.fail_on_low_band_count:
                violations.append(message)
            else:
                warnings.append(message)
            continue

        _check_regression(
            violations,
            candidate_metrics,
            baseline_metrics,
            "mae",
            thresholds.max_band_mae_regression,
            f"{band} MAE",
        )
        _check_absolute_bias(violations, candidate_metrics, thresholds.max_abs_band_bias, f"{band} bias")


def _compact_report(report: dict[str, Any] | None) -> dict[str, Any] | None:
    if report is None:
        return None
    return {
        "count": report.get("count"),
        "overall": report.get("overall", {}),
        "by_rating_band": report.get("by_rating_band", {}),
    }


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return None


def _required_number(metrics: dict[str, Any], key: str) -> float:
    value = _number(metrics.get(key))
    if value is None:
        raise ValueError(f"Missing or non-finite metric: {key}")
    return value


def _validate_report(report: dict[str, Any], label: str) -> None:
    overall = report.get("overall")
    if not isinstance(overall, dict):
        raise ValueError(f"{label} report is missing required 'overall' metrics")
    for key in ["mae", "median_ae", "rmse", "bias"]:
        _required_number(overall, key)
    count = report.get("count", overall.get("count"))
    if count is not None:
        count_value = _number(count)
        if count_value is None or count_value <= 0:
            raise ValueError(f"{label} report has invalid count: {count}")
    bands = report.get("by_rating_band", {}) or {}
    if not isinstance(bands, dict):
        raise ValueError(f"{label} report by_rating_band must be an object")
    for band, metrics in bands.items():
        if not isinstance(metrics, dict):
            raise ValueError(f"{label} rating band {band} is not a metrics object")
        for key in ["mae", "rmse", "bias"]:
            _required_number(metrics, key)
        if int(metrics.get("count", 0) or 0) < 0:
            raise ValueError(f"{label} rating band {band} has invalid count")
