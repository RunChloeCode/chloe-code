"""models.json schema validation (Stage 5 extraction; pure, unit-testable)."""


def validate_config(cfg):
    """Problems with a models.json document (empty list = valid)."""
    problems = []
    if not isinstance(cfg, dict):
        return ["config is not a JSON object"]
    models = cfg.get("models")
    if not isinstance(models, list) or not models:
        return ["models must be a non-empty list"]
    seen = set()
    for i, m in enumerate(models):
        if not isinstance(m, dict):
            problems.append("models[%d] is not an object" % i)
            continue
        mid = str(m.get("id") or "").strip()
        if not mid:
            problems.append("models[%d] has no id" % i)
        elif mid in seen:
            problems.append("duplicate model id: %s" % mid)
        else:
            seen.add(mid)
        if not str(m.get("name") or "").strip():
            problems.append("model %s has no name" % (mid or i))
        if m.get("args") is not None and not isinstance(m.get("args"), list):
            problems.append("model %s args must be a list" % (mid or i))
    return problems
