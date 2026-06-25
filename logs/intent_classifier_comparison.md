# Intent Classifier Comparison

This experiment compares the Homework 4 intent classifier implemented with
`scikit-learn` against the LLM-based intent detector.

Dataset:

- Evaluation file: `classifier/data/intent_eval.csv`
- Examples: 30
- Labels: `search`, `extract`, `summarize`
- LLM model: `claude-haiku-4-5-20251001`

## Results

```text
sklearn TF-IDF + LogisticRegression
- accuracy: 0.97
- average latency: 0.0025s
- average confidence: 0.53
- confidence threshold: 0.50
- confident predictions: 16
- LLM fallback predictions: 14
- confident-only accuracy: 1.00
- token cost: 0

LLM classifier
- accuracy: 0.80
- average latency: 1.2392s
- prompt tokens: 14488
- completion tokens: 549
- total tokens: 15037
```

## Conclusion

The sklearn classifier is much faster and has no token cost. On this
project-specific evaluation set, it also achieved higher accuracy than the
LLM classifier. The confidence threshold keeps the system safe: when sklearn is
confident, it can route the request immediately; when confidence is low, the
supervisor can fall back to the LLM detector.

This validates the hybrid routing strategy used by the LangGraph supervisor:
use the cheap deterministic classifier first, then use the LLM only when the
classifier is uncertain.
