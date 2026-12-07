# Kết quả bước 3

| run | contract | mode | pass^1 | pass^k | format | prompt tok/call | tok/solved | label |
|---|---|---|---|---|---|---|---|---|
| base-tool-zero | tool | zero | 0.12 | 0.07 | 1.00 | 946 | 14724 | live |
| base-tool-few | tool | few | 0.28 | 0.27 | 1.00 | 1916 | 13769 | live |
| base-sql-few | sql | few | 0.31 | 0.17 | 0.68 | 471 | 1622 | live |
| adapted-tool-zero | tool | zero | 1.00 | 1.00 | 1.00 | 1056 | 3396 | live |
| adapted-sql-few | sql | few | 0.38 | 0.28 | 0.94 | 471 | 1334 | live |

```json
{
 "trained_contract": "tool",
 "best_base_prompt": "few",
 "k": 3,
 "pass_k": {
  "base_best": 0.2667,
  "adapted": 1.0
 },
 "tokens_per_solved": {
  "base_best": 13769,
  "adapted": 3396
 },
 "regression": {
  "contract": "sql",
  "base": 0.1667,
  "adapted": 0.2833,
  "delta": 0.1166
 }
}
```
