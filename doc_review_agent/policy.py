"""Manual review policy: approve below 0.20, reject above 0.80."""
import math


def load_policy(bundle, path=None):
    return {
        "lower": 0.20,
        "upper": 0.80,
        "policy_file": "Manual 0.20 / 0.80 override",
        "policy_mode": "manual",
        "model_version": bundle["model_version"],
    }


def decide(score, policy):
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Invalid fake-class score.")
    if score < policy["lower"]:
        return "approve"
    if score > policy["upper"]:
        return "reject"
    return "manual_review"
