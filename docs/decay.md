# Decay And Forgetting

Retention uses exponential decay with a configurable half-life:

```text
retention = exp(-ln(2) * age_days / effective_half_life)
```

Effective half-life increases with importance, confidence, and access count. Protected memories are pinned at full retention. Low-retention memories are archived or soft-deleted according to `RetentionConfig`.

