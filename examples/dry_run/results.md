# Results

## Arm SIM

| bucket | S | ratio | hit overall | hit shared | hit private | ceiling | TTFT p95 (s) | ITL mean (s) | thr (req/s) | M0 | M1 | M2 | M3 | premature share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 80 | 4 | 0.18 | 0.8297 | 0.9688 | 0.7675 | 0.8297 | 0.024 | 0.0129 | 0.60 | 1.0000 | 0.0000 | 0.0000 | - | - |
| 80 | 16 | 0.64 | 0.8291 | 0.9922 | 0.7675 | 0.8291 | 0.036 | 0.0132 | 0.58 | 0.4550 | 0.5450 | 0.0000 | - | - |
| 80 | 32 | 1.24 | 0.6412 | 0.9961 | 0.2133 | 0.8292 | 0.075 | 0.0132 | 0.58 | 0.4067 | 0.1458 | 0.4474 | - | 0.4946 |
| 80 | 64 | 2.45 | 0.5839 | 0.9980 | 0.0432 | 0.8292 | 0.076 | 0.0131 | 0.58 | 0.3986 | 0.0289 | 0.5725 | - | 0.5007 |

Knee (arm SIM, rule PLAN 7.3): 1.24

Attribution note: M3 cannot be separated with the available signals; M2+M3 are reported merged (PLAN section 6.3 fallback; the missing transfer-failure signal is upstream issue #35808).
