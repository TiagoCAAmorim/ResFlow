# Test results of the fine-tuned fluvial model

Results of the 15 Upper Ness (fluvial) 32x32 test cases for the state model fine-tuned on the Upper Ness set
(`weights/state_2d_1d_fluvial_ft`), in the two modes of [../final_model](../final_model/README.md): imposed well volumes
and the rate model (the same rate weights as the final model). The cases are the same as in
`../final_model/fluvial_32x32`, where the same cases are evaluated with the model trained on Tarbert only, without
fine-tuning. Files, units, metric definitions and the way the figures are made are as described there.

- `all_rollouts.csv`: one row per case, metrics at day 1825 in both modes.
- `summary.csv`: medians over the 15 cases with 95 % bootstrap intervals (rows: mode x day 1000 and 1825; cumulative errors only in the rate rows).
- `fluvial_32x32/<case>/`: `perm.png`, `maps_imposed.png`, `maps_rate.png`, `wells_rate.png`, `metrics.csv` and `evolution_rate.gif` (pressure and water saturation, simulator, proxy and error, rate mode, day 0 to 1825).

The rollouts were computed once with the fine-tuned model on the IMEX reference runs and are the source of every figure and
metric here (published draw; GPU rollouts are not bit-reproducible).

## Medians over the 15 cases: fine-tuned vs. not fine-tuned

P MAE in MPa; MBe in %.

| Mode | Day | Model | P R2 | P MAE | Sw R2 | Sw MAE | MBe oil % | MBe water % | Cum. oil err % |
|---|---|---|---|---|---|---|---|---|---|
| imposed | 1000 | fine-tuned | 0.9811 | 0.947 | 0.9993 | 0.000935 | 0.128 | 0.122 | - |
| imposed | 1000 | not fine-tuned | 0.2682 | 6.5 | 0.8743 | 0.0133 | 1.94 | 6.24 | - |
| imposed | 1825 | fine-tuned | 0.972 | 1.14 | 0.9986 | 0.00192 | 0.131 | 0.206 | - |
| imposed | 1825 | not fine-tuned | -0.2654 | 9.2 | 0.8162 | 0.0204 | 2.75 | 7.99 | - |
| rate | 1000 | fine-tuned | 0.9993 | 0.125 | 0.9995 | 0.000892 | 0.12 | 4.95 | 2.92 |
| rate | 1000 | not fine-tuned | 0.8441 | 1.42 | 0.9184 | 0.0101 | 1.79 | 8.88 | 5.67 |
| rate | 1825 | fine-tuned | 0.9978 | 0.275 | 0.9987 | 0.00164 | 0.164 | 14.8 | 2.28 |
| rate | 1825 | not fine-tuned | 0.7755 | 1.64 | 0.8913 | 0.0137 | 2.97 | 29.5 | 9.13 |

## Cases

Metrics at day 1825. P MAE in MPa.

| Case | Wells | BHP | Imposed P R2 | P MAE | Sw R2 | Rate P R2 | P MAE | Sw R2 | MBe oil % | MBe water % | Figures |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L49_32x32_01_2P1I_variable | 2P1I | variable | 0.9674 | 0.897 | 0.9988 | 0.9915 | 0.445 | 0.9984 | 0.000627 | 155 | [perm](fluvial_32x32/L49_32x32_01_2P1I_variable/perm.png), [imposed](fluvial_32x32/L49_32x32_01_2P1I_variable/maps_imposed.png), [rate](fluvial_32x32/L49_32x32_01_2P1I_variable/maps_rate.png), [wells](fluvial_32x32/L49_32x32_01_2P1I_variable/wells_rate.png), [csv](fluvial_32x32/L49_32x32_01_2P1I_variable/metrics.csv), [gif](fluvial_32x32/L49_32x32_01_2P1I_variable/evolution_rate.gif) |
| L49_32x32_02_2P1I_fixed | 2P1I | fixed | 0.9491 | 1.97 | 0.9989 | 0.9989 | 0.122 | 0.9989 | 0.0544 | 4.56 | [perm](fluvial_32x32/L49_32x32_02_2P1I_fixed/perm.png), [imposed](fluvial_32x32/L49_32x32_02_2P1I_fixed/maps_imposed.png), [rate](fluvial_32x32/L49_32x32_02_2P1I_fixed/maps_rate.png), [wells](fluvial_32x32/L49_32x32_02_2P1I_fixed/wells_rate.png), [csv](fluvial_32x32/L49_32x32_02_2P1I_fixed/metrics.csv), [gif](fluvial_32x32/L49_32x32_02_2P1I_fixed/evolution_rate.gif) |
| L49_32x32_04_2P1I_variable | 2P1I | variable | 0.9964 | 0.402 | 0.9994 | 0.9995 | 0.114 | 0.9997 | 0.169 | 0.552 | [perm](fluvial_32x32/L49_32x32_04_2P1I_variable/perm.png), [imposed](fluvial_32x32/L49_32x32_04_2P1I_variable/maps_imposed.png), [rate](fluvial_32x32/L49_32x32_04_2P1I_variable/maps_rate.png), [wells](fluvial_32x32/L49_32x32_04_2P1I_variable/wells_rate.png), [csv](fluvial_32x32/L49_32x32_04_2P1I_variable/metrics.csv), [gif](fluvial_32x32/L49_32x32_04_2P1I_variable/evolution_rate.gif) |
| L59_32x32_00_4P2I_fixed | 4P2I | fixed | 0.9411 | 1.64 | 0.9973 | 0.9981 | 0.276 | 0.9977 | 0.164 | 14.8 | [perm](fluvial_32x32/L59_32x32_00_4P2I_fixed/perm.png), [imposed](fluvial_32x32/L59_32x32_00_4P2I_fixed/maps_imposed.png), [rate](fluvial_32x32/L59_32x32_00_4P2I_fixed/maps_rate.png), [wells](fluvial_32x32/L59_32x32_00_4P2I_fixed/wells_rate.png), [csv](fluvial_32x32/L59_32x32_00_4P2I_fixed/metrics.csv), [gif](fluvial_32x32/L59_32x32_00_4P2I_fixed/evolution_rate.gif) |
| L59_32x32_01_6P3I_variable | 6P3I | variable | 0.9605 | 1.29 | 0.9942 | 0.9944 | 0.275 | 0.9987 | 0.709 | 245 | [perm](fluvial_32x32/L59_32x32_01_6P3I_variable/perm.png), [imposed](fluvial_32x32/L59_32x32_01_6P3I_variable/maps_imposed.png), [rate](fluvial_32x32/L59_32x32_01_6P3I_variable/maps_rate.png), [wells](fluvial_32x32/L59_32x32_01_6P3I_variable/wells_rate.png), [csv](fluvial_32x32/L59_32x32_01_6P3I_variable/metrics.csv), [gif](fluvial_32x32/L59_32x32_01_6P3I_variable/evolution_rate.gif) |
| L59_32x32_03_5P2I_fixed | 5P2I | fixed | 0.996 | 0.569 | 0.9991 | 0.9997 | 0.099 | 0.9991 | 0.292 | 1.65 | [perm](fluvial_32x32/L59_32x32_03_5P2I_fixed/perm.png), [imposed](fluvial_32x32/L59_32x32_03_5P2I_fixed/maps_imposed.png), [rate](fluvial_32x32/L59_32x32_03_5P2I_fixed/maps_rate.png), [wells](fluvial_32x32/L59_32x32_03_5P2I_fixed/wells_rate.png), [csv](fluvial_32x32/L59_32x32_03_5P2I_fixed/metrics.csv), [gif](fluvial_32x32/L59_32x32_03_5P2I_fixed/evolution_rate.gif) |
| L59_32x32_04_2P1I_variable | 2P1I | variable | 0.8553 | 1.39 | 0.9749 | 0.9509 | 0.849 | 0.9875 | 0.0316 | 5.02 | [perm](fluvial_32x32/L59_32x32_04_2P1I_variable/perm.png), [imposed](fluvial_32x32/L59_32x32_04_2P1I_variable/maps_imposed.png), [rate](fluvial_32x32/L59_32x32_04_2P1I_variable/maps_rate.png), [wells](fluvial_32x32/L59_32x32_04_2P1I_variable/wells_rate.png), [csv](fluvial_32x32/L59_32x32_04_2P1I_variable/metrics.csv), [gif](fluvial_32x32/L59_32x32_04_2P1I_variable/evolution_rate.gif) |
| L60_32x32_00_2P1I_fixed | 2P1I | fixed | 0.6894 | 3.02 | 0.9973 | 0.9821 | 0.64 | 0.9986 | 0.969 | 65.6 | [perm](fluvial_32x32/L60_32x32_00_2P1I_fixed/perm.png), [imposed](fluvial_32x32/L60_32x32_00_2P1I_fixed/maps_imposed.png), [rate](fluvial_32x32/L60_32x32_00_2P1I_fixed/maps_rate.png), [wells](fluvial_32x32/L60_32x32_00_2P1I_fixed/wells_rate.png), [csv](fluvial_32x32/L60_32x32_00_2P1I_fixed/metrics.csv), [gif](fluvial_32x32/L60_32x32_00_2P1I_fixed/evolution_rate.gif) |
| L60_32x32_00_5P2I_fixed | 5P2I | fixed | 0.9772 | 1.26 | 0.9937 | 0.985 | 0.694 | 0.9888 | 0.581 | 267 | [perm](fluvial_32x32/L60_32x32_00_5P2I_fixed/perm.png), [imposed](fluvial_32x32/L60_32x32_00_5P2I_fixed/maps_imposed.png), [rate](fluvial_32x32/L60_32x32_00_5P2I_fixed/maps_rate.png), [wells](fluvial_32x32/L60_32x32_00_5P2I_fixed/wells_rate.png), [csv](fluvial_32x32/L60_32x32_00_5P2I_fixed/metrics.csv), [gif](fluvial_32x32/L60_32x32_00_5P2I_fixed/evolution_rate.gif) |
| L60_32x32_02_4P2I_fixed | 4P2I | fixed | 0.972 | 1.09 | 0.9958 | 0.9978 | 0.243 | 0.9926 | 0.04 | 24.3 | [perm](fluvial_32x32/L60_32x32_02_4P2I_fixed/perm.png), [imposed](fluvial_32x32/L60_32x32_02_4P2I_fixed/maps_imposed.png), [rate](fluvial_32x32/L60_32x32_02_4P2I_fixed/maps_rate.png), [wells](fluvial_32x32/L60_32x32_02_4P2I_fixed/wells_rate.png), [csv](fluvial_32x32/L60_32x32_02_4P2I_fixed/metrics.csv), [gif](fluvial_32x32/L60_32x32_02_4P2I_fixed/evolution_rate.gif) |
| L60_32x32_05_2P1I_fixed | 2P1I | fixed | 0.994 | 0.527 | 0.9979 | 0.9946 | 0.446 | 0.9982 | 0.0268 | 2.79 | [perm](fluvial_32x32/L60_32x32_05_2P1I_fixed/perm.png), [imposed](fluvial_32x32/L60_32x32_05_2P1I_fixed/maps_imposed.png), [rate](fluvial_32x32/L60_32x32_05_2P1I_fixed/maps_rate.png), [wells](fluvial_32x32/L60_32x32_05_2P1I_fixed/wells_rate.png), [csv](fluvial_32x32/L60_32x32_05_2P1I_fixed/metrics.csv), [gif](fluvial_32x32/L60_32x32_05_2P1I_fixed/evolution_rate.gif) |
| L60_32x32_05_4P2I_fixed | 4P2I | fixed | 0.9876 | 0.705 | 0.9988 | 0.9983 | 0.179 | 0.9989 | 0.05 | 3.19 | [perm](fluvial_32x32/L60_32x32_05_4P2I_fixed/perm.png), [imposed](fluvial_32x32/L60_32x32_05_4P2I_fixed/maps_imposed.png), [rate](fluvial_32x32/L60_32x32_05_4P2I_fixed/maps_rate.png), [wells](fluvial_32x32/L60_32x32_05_4P2I_fixed/wells_rate.png), [csv](fluvial_32x32/L60_32x32_05_4P2I_fixed/metrics.csv), [gif](fluvial_32x32/L60_32x32_05_4P2I_fixed/evolution_rate.gif) |
| L61_32x32_01_3P2I_variable | 3P2I | variable | 0.6643 | 4.43 | 0.9986 | 0.9768 | 0.281 | 0.9991 | 0.866 | 123 | [perm](fluvial_32x32/L61_32x32_01_3P2I_variable/perm.png), [imposed](fluvial_32x32/L61_32x32_01_3P2I_variable/maps_imposed.png), [rate](fluvial_32x32/L61_32x32_01_3P2I_variable/maps_rate.png), [wells](fluvial_32x32/L61_32x32_01_3P2I_variable/wells_rate.png), [csv](fluvial_32x32/L61_32x32_01_3P2I_variable/metrics.csv), [gif](fluvial_32x32/L61_32x32_01_3P2I_variable/evolution_rate.gif) |
| L61_32x32_02_6P4I_fixed | 6P4I | fixed | 0.9891 | 0.657 | 0.9995 | 0.999 | 0.175 | 0.9994 | 0.136 | 31.2 | [perm](fluvial_32x32/L61_32x32_02_6P4I_fixed/perm.png), [imposed](fluvial_32x32/L61_32x32_02_6P4I_fixed/maps_imposed.png), [rate](fluvial_32x32/L61_32x32_02_6P4I_fixed/maps_rate.png), [wells](fluvial_32x32/L61_32x32_02_6P4I_fixed/wells_rate.png), [csv](fluvial_32x32/L61_32x32_02_6P4I_fixed/metrics.csv), [gif](fluvial_32x32/L61_32x32_02_6P4I_fixed/evolution_rate.gif) |
| L61_32x32_03_2P1I_fixed | 2P1I | fixed | 0.9863 | 1.14 | 0.9995 | 0.9998 | 0.079 | 0.9995 | 0.246 | 0.213 | [perm](fluvial_32x32/L61_32x32_03_2P1I_fixed/perm.png), [imposed](fluvial_32x32/L61_32x32_03_2P1I_fixed/maps_imposed.png), [rate](fluvial_32x32/L61_32x32_03_2P1I_fixed/maps_rate.png), [wells](fluvial_32x32/L61_32x32_03_2P1I_fixed/wells_rate.png), [csv](fluvial_32x32/L61_32x32_03_2P1I_fixed/metrics.csv), [gif](fluvial_32x32/L61_32x32_03_2P1I_fixed/evolution_rate.gif) |
