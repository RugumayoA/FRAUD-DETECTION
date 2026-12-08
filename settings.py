"""All tunable thresholds in one place, with per-business overrides.

`DEFAULTS` holds the system-wide values. A business can override any field; the
overrides are stored as JSON in the `business_settings` table (see storage.py) and
merged with `settings_for()`. Nothing else in the code hard-codes a threshold.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace
from datetime import timedelta, timezone, tzinfo
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

WEIGHTS = ("HIGH", "MEDIUM", "LOW")

# The experimental ML model must not change the tier unless this is switched on
# (system-wide default; a business can override `use_ml_in_tier`). On the MoMTSim
# benchmark the model performed at chance level (test ROC-AUC 0.539).
USE_ML_IN_TIER = False


@dataclass(frozen=True)
class Settings:
    timezone: str = "Africa/Kampala"

    # R1 float/balance mismatch: |(balance_after - balance_before) - amount| > tolerance
    balance_tolerance_ugx: float = 0.0

    # R2 burst to business: count in the last M minutes > max(N_min, multiplier x usual)
    burst_window_minutes: int = 10          # M
    burst_min_payments: int = 5             # N_min
    burst_multiplier: float = 3.0
    burst_baseline_days: int = 7            # history used to work out "usual"

    # R3 burst from one payer: same payer > K payments in the last M minutes
    payer_window_minutes: int = 10          # M for R3
    payer_max_payments: int = 3             # K

    # R4 odd hours, local time. Start is inclusive, end is exclusive; wraps past midnight.
    odd_hours_start: str = "23:00"
    odd_hours_end: str = "05:00"

    # R5 small amount: amount < limit
    small_amount_limit_ugx: float = 1000.0

    # Tier logic
    rule_weights: dict = field(default_factory=lambda: {
        "R1": "HIGH", "R2": "MEDIUM", "R3": "MEDIUM", "R4": "LOW", "R5": "LOW"})
    low_rules_for_review: int = 2           # this many LOW rules -> "Flag for review"

    # Experimental ML signal (informational unless use_ml_in_tier is True)
    use_ml_in_tier: bool = USE_ML_IN_TIER
    ml_weight: str = "LOW"                  # weight of an ML flag when use_ml_in_tier is True

    def tz(self) -> tzinfo:
        try:
            return ZoneInfo(self.timezone)
        except ZoneInfoNotFoundError:
            # Uganda is UTC+3 all year (no daylight saving), so this fallback is exact.
            return timezone(timedelta(hours=3), "EAT")

    def to_dict(self) -> dict:
        return asdict(self)


DEFAULTS = Settings()
_FIELDS = {f.name: f for f in fields(Settings)}


def _parse_hhmm(value: str) -> int:
    h, m = str(value).strip().split(":")
    h, m = int(h), int(m)
    if not (0 <= h <= 23 and 0 <= m <= 59):
        raise ValueError
    return h * 60 + m


def validate_overrides(overrides: dict) -> dict:
    """Return cleaned overrides, or raise ValueError naming the bad field."""
    if not isinstance(overrides, dict):
        raise ValueError("overrides must be an object")
    clean = {}
    for key, value in overrides.items():
        if key not in _FIELDS:
            raise ValueError(f"unknown setting: {key}")
        default = getattr(DEFAULTS, key)
        try:
            if isinstance(default, bool):
                if not isinstance(value, bool):
                    raise ValueError
                clean[key] = value
            elif isinstance(default, int):
                clean[key] = int(value)
                if clean[key] < 0 or clean[key] != float(value):
                    raise ValueError
            elif isinstance(default, float):
                clean[key] = float(value)
                if clean[key] < 0:
                    raise ValueError
            elif key in ("odd_hours_start", "odd_hours_end"):
                _parse_hhmm(value)
                clean[key] = str(value).strip()
            elif key == "rule_weights":
                if not isinstance(value, dict) or set(value) - set(DEFAULTS.rule_weights):
                    raise ValueError
                if any(v not in WEIGHTS for v in value.values()):
                    raise ValueError
                clean[key] = {**DEFAULTS.rule_weights, **value}
            elif key == "ml_weight":
                if value not in WEIGHTS:
                    raise ValueError
                clean[key] = value
            elif key == "timezone":
                ZoneInfo(str(value))
                clean[key] = str(value)
            else:
                clean[key] = value
        except (TypeError, ValueError, ZoneInfoNotFoundError):
            raise ValueError(f"invalid value for {key}: {value!r}") from None
    if clean.get("burst_window_minutes", 1) == 0 or clean.get("payer_window_minutes", 1) == 0:
        raise ValueError("window minutes must be at least 1")
    return clean


def settings_for(overrides: dict | None = None, base: Settings = DEFAULTS) -> Settings:
    """Defaults merged with one business's overrides."""
    return replace(base, **validate_overrides(overrides or {}))


def minutes_of(hhmm: str) -> int:
    return _parse_hhmm(hhmm)
