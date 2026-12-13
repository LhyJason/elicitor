# Results: m17_full

- Personas: 48 (eval split), replicates: 5, budgets: 3, 5, 8
- Simulator: llm, LLM provider: ollama
- Cells finished: 55 of 55
- Run fingerprint: `5af0ca8be62c0b22`, package version 0.2.0

Means over personas (replicates averaged first) with 95 % bootstrap CIs.

## Budget K = 3

| arm | regret | mass_on_truth | importance_mass | hit@1 | map_accuracy | log_loss | violations | turns |
|---|---|---|---|---|---|---|---|---|
| `sel=fixed,upd=rule,phr=tpl` | 0.231 [0.200, 0.262] | 0.385 [0.376, 0.395] | 0.432 [0.420, 0.443] | 0.029 [0.000, 0.071] | 0.498 [0.469, 0.528] | 1.701 [1.647, 1.757] | 1.833 [1.629, 2.038] | 3.000 [3.000, 3.000] |
| `sel=fixed,upd=llm,phr=tpl` | 0.239 [0.207, 0.271] | 0.411 [0.403, 0.419] | 0.431 [0.420, 0.443] | 0.042 [0.000, 0.104] | 0.516 [0.487, 0.545] | 1.598 [1.555, 1.641] | 1.696 [1.512, 1.875] | 3.000 [3.000, 3.000] |
| `sel=random,upd=rule,phr=tpl` | 0.241 [0.215, 0.269] | 0.334 [0.324, 0.343] | 0.446 [0.434, 0.458] | 0.042 [0.013, 0.079] | 0.436 [0.405, 0.468] | 1.822 [1.775, 1.872] | 2.500 [2.337, 2.658] | 3.000 [3.000, 3.000] |
| `sel=random,upd=llm,phr=tpl` | 0.249 [0.225, 0.272] | 0.346 [0.336, 0.355] | 0.460 [0.448, 0.471] | 0.046 [0.013, 0.092] | 0.443 [0.413, 0.471] | 1.786 [1.741, 1.833] | 2.375 [2.212, 2.546] | 3.000 [3.000, 3.000] |
| `sel=max_entropy,upd=rule,phr=tpl` | 0.169 [0.136, 0.203] | 0.404 [0.396, 0.413] | 0.431 [0.420, 0.442] | 0.167 [0.071, 0.271] | 0.529 [0.501, 0.556] | 1.538 [1.493, 1.585] | 2.675 [2.413, 2.942] | 3.000 [3.000, 3.000] |
| `sel=max_entropy,upd=llm,phr=tpl` | 0.161 [0.129, 0.194] | 0.409 [0.401, 0.418] | 0.431 [0.420, 0.443] | 0.133 [0.046, 0.233] | 0.538 [0.509, 0.567] | 1.511 [1.468, 1.555] | 2.692 [2.442, 2.946] | 3.000 [3.000, 3.000] |
| `sel=eig,upd=rule,phr=tpl` | 0.169 [0.136, 0.203] | 0.404 [0.396, 0.413] | 0.431 [0.420, 0.442] | 0.167 [0.071, 0.271] | 0.529 [0.501, 0.556] | 1.538 [1.493, 1.585] | 2.675 [2.413, 2.942] | 3.000 [3.000, 3.000] |
| `sel=eig,upd=llm,phr=tpl` | 0.161 [0.129, 0.194] | 0.409 [0.401, 0.418] | 0.431 [0.420, 0.443] | 0.133 [0.046, 0.233] | 0.538 [0.509, 0.567] | 1.511 [1.468, 1.555] | 2.692 [2.442, 2.946] | 3.000 [3.000, 3.000] |
| `sel=evoi,upd=rule,phr=tpl` | 0.154 [0.126, 0.185] | 0.374 [0.363, 0.385] | 0.431 [0.420, 0.443] | 0.092 [0.025, 0.175] | 0.472 [0.441, 0.504] | 1.698 [1.649, 1.750] | 2.779 [2.512, 3.054] | 3.000 [3.000, 3.000] |
| `sel=evoi,upd=llm,phr=tpl` | 0.147 [0.119, 0.176] | 0.386 [0.376, 0.397] | 0.431 [0.420, 0.443] | 0.125 [0.042, 0.221] | 0.486 [0.456, 0.516] | 1.651 [1.610, 1.693] | 2.717 [2.442, 2.992] | 3.000 [3.000, 3.000] |

## Budget K = 5

| arm | regret | mass_on_truth | importance_mass | hit@1 | map_accuracy | log_loss | violations | turns |
|---|---|---|---|---|---|---|---|---|
| `sel=fixed,upd=rule,phr=tpl` | 0.226 [0.191, 0.260] | 0.442 [0.432, 0.453] | 0.432 [0.420, 0.443] | 0.075 [0.013, 0.154] | 0.554 [0.528, 0.582] | 1.558 [1.501, 1.618] | 1.558 [1.358, 1.763] | 5.000 [5.000, 5.000] |
| `sel=fixed,upd=llm,phr=tpl` | 0.209 [0.175, 0.242] | 0.489 [0.480, 0.497] | 0.431 [0.420, 0.443] | 0.092 [0.021, 0.175] | 0.592 [0.566, 0.619] | 1.375 [1.334, 1.417] | 1.346 [1.137, 1.554] | 5.000 [5.000, 5.000] |
| `sel=random,upd=rule,phr=tpl` | 0.224 [0.198, 0.250] | 0.363 [0.352, 0.373] | 0.456 [0.444, 0.467] | 0.071 [0.029, 0.121] | 0.471 [0.442, 0.501] | 1.732 [1.682, 1.782] | 2.371 [2.196, 2.546] | 5.000 [5.000, 5.000] |
| `sel=random,upd=llm,phr=tpl` | 0.212 [0.188, 0.237] | 0.383 [0.373, 0.393] | 0.480 [0.467, 0.493] | 0.062 [0.021, 0.113] | 0.492 [0.464, 0.520] | 1.667 [1.623, 1.714] | 2.267 [2.100, 2.438] | 5.000 [5.000, 5.000] |
| `sel=max_entropy,upd=rule,phr=tpl` | 0.110 [0.083, 0.139] | 0.463 [0.451, 0.474] | 0.431 [0.420, 0.443] | 0.238 [0.129, 0.354] | 0.605 [0.577, 0.634] | 1.344 [1.296, 1.393] | 2.833 [2.617, 3.050] | 5.000 [5.000, 5.000] |
| `sel=max_entropy,upd=llm,phr=tpl` | 0.113 [0.087, 0.141] | 0.469 [0.457, 0.481] | 0.431 [0.420, 0.443] | 0.217 [0.108, 0.337] | 0.619 [0.588, 0.649] | 1.310 [1.265, 1.357] | 2.775 [2.550, 3.000] | 5.000 [5.000, 5.000] |
| `sel=eig,upd=rule,phr=tpl` | 0.110 [0.083, 0.139] | 0.463 [0.451, 0.474] | 0.431 [0.420, 0.443] | 0.238 [0.129, 0.354] | 0.605 [0.577, 0.634] | 1.344 [1.296, 1.393] | 2.833 [2.617, 3.050] | 5.000 [5.000, 5.000] |
| `sel=eig,upd=llm,phr=tpl` | 0.113 [0.087, 0.141] | 0.469 [0.457, 0.481] | 0.431 [0.420, 0.443] | 0.217 [0.108, 0.337] | 0.619 [0.588, 0.649] | 1.310 [1.265, 1.357] | 2.775 [2.550, 3.000] | 5.000 [5.000, 5.000] |
| `sel=evoi,upd=rule,phr=tpl` | 0.119 [0.090, 0.153] | 0.412 [0.398, 0.426] | 0.433 [0.422, 0.445] | 0.225 [0.117, 0.342] | 0.511 [0.479, 0.543] | 1.606 [1.549, 1.665] | 2.604 [2.313, 2.888] | 5.000 [5.000, 5.000] |
| `sel=evoi,upd=llm,phr=tpl` | 0.096 [0.071, 0.123] | 0.441 [0.429, 0.453] | 0.431 [0.420, 0.443] | 0.221 [0.108, 0.342] | 0.542 [0.512, 0.572] | 1.492 [1.450, 1.535] | 2.633 [2.350, 2.912] | 5.000 [5.000, 5.000] |
| `sel=eig_mc,upd=llm,phr=tpl` | 0.111 [0.084, 0.141] | 0.482 [0.472, 0.492] | 0.431 [0.420, 0.443] | 0.238 [0.125, 0.362] | 0.599 [0.573, 0.625] | 1.358 [1.317, 1.399] | 2.433 [2.196, 2.663] | 5.000 [5.000, 5.000] |

## Budget K = 8

| arm | regret | mass_on_truth | importance_mass | hit@1 | map_accuracy | log_loss | violations | turns |
|---|---|---|---|---|---|---|---|---|
| `sel=fixed,upd=rule,phr=tpl` | 0.101 [0.076, 0.127] | 0.531 [0.518, 0.544] | 0.435 [0.423, 0.447] | 0.254 [0.150, 0.367] | 0.661 [0.635, 0.688] | 1.281 [1.221, 1.343] | 2.296 [2.067, 2.521] | 8.000 [8.000, 8.000] |
| `sel=fixed,upd=llm,phr=tpl` | 0.073 [0.051, 0.096] | 0.587 [0.575, 0.600] | 0.431 [0.420, 0.443] | 0.325 [0.196, 0.458] | 0.714 [0.689, 0.740] | 1.060 [1.020, 1.102] | 2.188 [1.933, 2.446] | 8.000 [8.000, 8.000] |
| `sel=random,upd=rule,phr=tpl` | 0.183 [0.162, 0.205] | 0.402 [0.391, 0.413] | 0.474 [0.461, 0.487] | 0.117 [0.067, 0.179] | 0.520 [0.492, 0.549] | 1.614 [1.563, 1.668] | 2.483 [2.325, 2.654] | 8.000 [8.000, 8.000] |
| `sel=random,upd=llm,phr=tpl` | 0.197 [0.174, 0.221] | 0.435 [0.424, 0.446] | 0.513 [0.498, 0.528] | 0.092 [0.046, 0.142] | 0.551 [0.526, 0.576] | 1.507 [1.463, 1.554] | 2.229 [2.058, 2.396] | 8.000 [8.000, 8.000] |
| `sel=max_entropy,upd=rule,phr=tpl` | 0.096 [0.072, 0.122] | 0.544 [0.530, 0.558] | 0.433 [0.422, 0.445] | 0.258 [0.142, 0.379] | 0.712 [0.684, 0.740] | 1.089 [1.032, 1.149] | 2.592 [2.354, 2.829] | 8.000 [8.000, 8.000] |
| `sel=max_entropy,upd=llm,phr=tpl` | 0.097 [0.071, 0.125] | 0.581 [0.567, 0.594] | 0.431 [0.420, 0.443] | 0.275 [0.158, 0.396] | 0.749 [0.723, 0.775] | 0.973 [0.926, 1.022] | 2.554 [2.333, 2.783] | 8.000 [8.000, 8.000] |
| `sel=eig,upd=rule,phr=tpl` | 0.101 [0.076, 0.126] | 0.541 [0.528, 0.555] | 0.433 [0.422, 0.445] | 0.246 [0.137, 0.362] | 0.704 [0.678, 0.732] | 1.104 [1.048, 1.162] | 2.571 [2.333, 2.808] | 8.000 [8.000, 8.000] |
| `sel=eig,upd=llm,phr=tpl` | 0.097 [0.071, 0.125] | 0.581 [0.567, 0.594] | 0.431 [0.420, 0.443] | 0.275 [0.158, 0.396] | 0.750 [0.724, 0.776] | 0.972 [0.926, 1.020] | 2.563 [2.337, 2.796] | 8.000 [8.000, 8.000] |
| `sel=evoi,upd=rule,phr=tpl` | 0.103 [0.077, 0.132] | 0.461 [0.443, 0.479] | 0.435 [0.424, 0.447] | 0.217 [0.113, 0.333] | 0.561 [0.531, 0.591] | 1.481 [1.409, 1.556] | 2.642 [2.375, 2.904] | 8.000 [8.000, 8.000] |
| `sel=evoi,upd=llm,phr=tpl` | 0.081 [0.061, 0.104] | 0.520 [0.505, 0.534] | 0.431 [0.420, 0.443] | 0.267 [0.150, 0.392] | 0.618 [0.590, 0.645] | 1.270 [1.223, 1.317] | 2.671 [2.383, 2.954] | 8.000 [8.000, 8.000] |

## Paired comparisons

A − B per persona, Wilcoxon signed-rank (two-sided), Holm-adjusted within each metric. W/T/L counts personas where A is better / tied / worse.

### regret (lower is better)

| A | B | K | A − B [95 % CI] | W/T/L | p | p (Holm) |
|---|---|---|---|---|---|---|
| `sel=evoi,upd=llm,phr=tpl` | `sel=eig,upd=llm,phr=tpl` | 3 | -0.014 [-0.048, +0.020] | 21/8/19 | 0.420 | 1.000 |
| `sel=evoi,upd=llm,phr=tpl` | `sel=eig,upd=llm,phr=tpl` | 5 | -0.017 [-0.037, +0.001] | 18/20/10 | 0.109 | 1.000 |
| `sel=evoi,upd=llm,phr=tpl` | `sel=eig,upd=llm,phr=tpl` | 8 | -0.016 [-0.042, +0.010] | 19/18/11 | 0.191 | 1.000 |
| `sel=evoi,upd=rule,phr=tpl` | `sel=eig,upd=rule,phr=tpl` | 3 | -0.015 [-0.052, +0.023] | 23/7/18 | 0.441 | 1.000 |
| `sel=evoi,upd=rule,phr=tpl` | `sel=eig,upd=rule,phr=tpl` | 5 | +0.009 [-0.019, +0.039] | 15/16/17 | 0.772 | 1.000 |
| `sel=evoi,upd=rule,phr=tpl` | `sel=eig,upd=rule,phr=tpl` | 8 | +0.002 [-0.022, +0.031] | 20/16/12 | 0.501 | 1.000 |
| `sel=eig,upd=llm,phr=tpl` | `sel=fixed,upd=llm,phr=tpl` | 3 | -0.079 [-0.116, -0.042] | 33/3/12 | <0.001 | 0.011 |
| `sel=eig,upd=llm,phr=tpl` | `sel=fixed,upd=llm,phr=tpl` | 5 | -0.095 [-0.138, -0.054] | 35/2/11 | <0.001 | 0.003 |
| `sel=eig,upd=llm,phr=tpl` | `sel=fixed,upd=llm,phr=tpl` | 8 | +0.025 [+0.000, +0.048] | 11/15/22 | 0.037 | 1.000 |
| `sel=eig,upd=llm,phr=tpl` | `sel=random,upd=llm,phr=tpl` | 3 | -0.088 [-0.118, -0.057] | 40/1/7 | <0.001 | <0.001 |
| `sel=eig,upd=llm,phr=tpl` | `sel=random,upd=llm,phr=tpl` | 5 | -0.098 [-0.129, -0.069] | 42/0/6 | <0.001 | <0.001 |
| `sel=eig,upd=llm,phr=tpl` | `sel=random,upd=llm,phr=tpl` | 8 | -0.100 [-0.130, -0.071] | 41/0/7 | <0.001 | <0.001 |
| `sel=eig,upd=rule,phr=tpl` | `sel=fixed,upd=rule,phr=tpl` | 3 | -0.062 [-0.103, -0.022] | 31/1/16 | 0.009 | 0.281 |
| `sel=eig,upd=rule,phr=tpl` | `sel=fixed,upd=rule,phr=tpl` | 5 | -0.116 [-0.157, -0.074] | 39/2/7 | <0.001 | <0.001 |
| `sel=eig,upd=rule,phr=tpl` | `sel=fixed,upd=rule,phr=tpl` | 8 | -0.000 [-0.030, +0.028] | 18/12/18 | 0.932 | 1.000 |
| `sel=eig,upd=rule,phr=tpl` | `sel=random,upd=rule,phr=tpl` | 3 | -0.072 [-0.105, -0.039] | 32/1/15 | <0.001 | 0.012 |
| `sel=eig,upd=rule,phr=tpl` | `sel=random,upd=rule,phr=tpl` | 5 | -0.114 [-0.145, -0.082] | 41/0/7 | <0.001 | <0.001 |
| `sel=eig,upd=rule,phr=tpl` | `sel=random,upd=rule,phr=tpl` | 8 | -0.083 [-0.107, -0.059] | 40/0/8 | <0.001 | <0.001 |
| `sel=eig,upd=llm,phr=tpl` | `sel=max_entropy,upd=llm,phr=tpl` | 3 | +0.000 [+0.000, +0.000] | 0/48/0 | 1.000 | 1.000 |
| `sel=eig,upd=llm,phr=tpl` | `sel=max_entropy,upd=llm,phr=tpl` | 5 | +0.000 [+0.000, +0.000] | 0/48/0 | 1.000 | 1.000 |
| `sel=eig,upd=llm,phr=tpl` | `sel=max_entropy,upd=llm,phr=tpl` | 8 | +0.000 [-0.001, +0.001] | 1/46/1 | 1.000 | 1.000 |
| `sel=eig,upd=rule,phr=tpl` | `sel=max_entropy,upd=rule,phr=tpl` | 3 | +0.000 [+0.000, +0.000] | 0/48/0 | 1.000 | 1.000 |
| `sel=eig,upd=rule,phr=tpl` | `sel=max_entropy,upd=rule,phr=tpl` | 5 | +0.000 [+0.000, +0.000] | 0/48/0 | 1.000 | 1.000 |
| `sel=eig,upd=rule,phr=tpl` | `sel=max_entropy,upd=rule,phr=tpl` | 8 | +0.004 [+0.001, +0.008] | 2/37/9 | 0.014 | 0.424 |
| `sel=eig_mc,upd=llm,phr=tpl` | `sel=eig,upd=llm,phr=tpl` | 5 | -0.002 [-0.025, +0.020] | 14/19/15 | 0.846 | 1.000 |
| `sel=eig_mc,upd=llm,phr=tpl` | `sel=evoi,upd=llm,phr=tpl` | 5 | +0.015 [-0.010, +0.040] | 15/19/14 | 0.238 | 1.000 |
| `sel=fixed,upd=llm,phr=tpl` | `sel=fixed,upd=rule,phr=tpl` | 3 | +0.008 [-0.016, +0.030] | 10/25/13 | 0.117 | 1.000 |
| `sel=fixed,upd=llm,phr=tpl` | `sel=fixed,upd=rule,phr=tpl` | 5 | -0.017 [-0.040, +0.004] | 18/17/13 | 0.217 | 1.000 |
| `sel=fixed,upd=llm,phr=tpl` | `sel=fixed,upd=rule,phr=tpl` | 8 | -0.028 [-0.052, -0.007] | 20/21/7 | 0.025 | 0.736 |
| `sel=random,upd=llm,phr=tpl` | `sel=random,upd=rule,phr=tpl` | 3 | +0.007 [-0.009, +0.023] | 18/2/28 | 0.184 | 1.000 |
| `sel=random,upd=llm,phr=tpl` | `sel=random,upd=rule,phr=tpl` | 5 | -0.012 [-0.034, +0.009] | 26/0/22 | 0.317 | 1.000 |
| `sel=random,upd=llm,phr=tpl` | `sel=random,upd=rule,phr=tpl` | 8 | +0.014 [-0.004, +0.032] | 16/0/32 | 0.088 | 1.000 |
| `sel=max_entropy,upd=llm,phr=tpl` | `sel=max_entropy,upd=rule,phr=tpl` | 3 | -0.008 [-0.023, +0.005] | 13/28/7 | 0.277 | 1.000 |
| `sel=max_entropy,upd=llm,phr=tpl` | `sel=max_entropy,upd=rule,phr=tpl` | 5 | +0.003 [-0.008, +0.015] | 10/29/9 | 0.679 | 1.000 |
| `sel=max_entropy,upd=llm,phr=tpl` | `sel=max_entropy,upd=rule,phr=tpl` | 8 | +0.001 [-0.019, +0.021] | 14/23/11 | 0.979 | 1.000 |
| `sel=eig,upd=llm,phr=tpl` | `sel=eig,upd=rule,phr=tpl` | 3 | -0.008 [-0.023, +0.005] | 13/28/7 | 0.277 | 1.000 |
| `sel=eig,upd=llm,phr=tpl` | `sel=eig,upd=rule,phr=tpl` | 5 | +0.003 [-0.008, +0.015] | 10/29/9 | 0.679 | 1.000 |
| `sel=eig,upd=llm,phr=tpl` | `sel=eig,upd=rule,phr=tpl` | 8 | -0.003 [-0.022, +0.016] | 14/23/11 | 0.771 | 1.000 |
| `sel=evoi,upd=llm,phr=tpl` | `sel=evoi,upd=rule,phr=tpl` | 3 | -0.007 [-0.021, +0.007] | 12/33/3 | 0.135 | 1.000 |
| `sel=evoi,upd=llm,phr=tpl` | `sel=evoi,upd=rule,phr=tpl` | 5 | -0.023 [-0.048, -0.003] | 18/23/7 | 0.037 | 1.000 |
| `sel=evoi,upd=llm,phr=tpl` | `sel=evoi,upd=rule,phr=tpl` | 8 | -0.022 [-0.045, -0.003] | 15/21/12 | 0.055 | 1.000 |

### mass_on_truth (higher is better)

| A | B | K | A − B [95 % CI] | W/T/L | p | p (Holm) |
|---|---|---|---|---|---|---|
| `sel=evoi,upd=llm,phr=tpl` | `sel=eig,upd=llm,phr=tpl` | 3 | -0.023 [-0.029, -0.017] | 2/0/46 | <0.001 | <0.001 |
| `sel=evoi,upd=llm,phr=tpl` | `sel=eig,upd=llm,phr=tpl` | 5 | -0.028 [-0.034, -0.021] | 4/0/44 | <0.001 | <0.001 |
| `sel=evoi,upd=llm,phr=tpl` | `sel=eig,upd=llm,phr=tpl` | 8 | -0.061 [-0.070, -0.053] | 0/0/48 | <0.001 | <0.001 |
| `sel=evoi,upd=rule,phr=tpl` | `sel=eig,upd=rule,phr=tpl` | 3 | -0.030 [-0.037, -0.024] | 3/0/45 | <0.001 | <0.001 |
| `sel=evoi,upd=rule,phr=tpl` | `sel=eig,upd=rule,phr=tpl` | 5 | -0.051 [-0.060, -0.042] | 1/0/47 | <0.001 | <0.001 |
| `sel=evoi,upd=rule,phr=tpl` | `sel=eig,upd=rule,phr=tpl` | 8 | -0.080 [-0.094, -0.067] | 2/0/46 | <0.001 | <0.001 |
| `sel=eig,upd=llm,phr=tpl` | `sel=fixed,upd=llm,phr=tpl` | 3 | -0.001 [-0.005, +0.002] | 29/0/19 | 0.886 | 1.000 |
| `sel=eig,upd=llm,phr=tpl` | `sel=fixed,upd=llm,phr=tpl` | 5 | -0.020 [-0.027, -0.013] | 14/0/34 | <0.001 | <0.001 |
| `sel=eig,upd=llm,phr=tpl` | `sel=fixed,upd=llm,phr=tpl` | 8 | -0.007 [-0.014, +0.000] | 25/0/23 | 0.325 | 1.000 |
| `sel=eig,upd=llm,phr=tpl` | `sel=random,upd=llm,phr=tpl` | 3 | +0.064 [+0.058, +0.069] | 47/0/1 | <0.001 | <0.001 |
| `sel=eig,upd=llm,phr=tpl` | `sel=random,upd=llm,phr=tpl` | 5 | +0.086 [+0.077, +0.094] | 47/0/1 | <0.001 | <0.001 |
| `sel=eig,upd=llm,phr=tpl` | `sel=random,upd=llm,phr=tpl` | 8 | +0.146 [+0.137, +0.154] | 48/0/0 | <0.001 | <0.001 |
| `sel=eig,upd=rule,phr=tpl` | `sel=fixed,upd=rule,phr=tpl` | 3 | +0.019 [+0.013, +0.025] | 42/0/6 | <0.001 | <0.001 |
| `sel=eig,upd=rule,phr=tpl` | `sel=fixed,upd=rule,phr=tpl` | 5 | +0.021 [+0.012, +0.030] | 38/0/10 | <0.001 | <0.001 |
| `sel=eig,upd=rule,phr=tpl` | `sel=fixed,upd=rule,phr=tpl` | 8 | +0.010 [-0.001, +0.021] | 32/0/16 | 0.065 | 0.849 |
| `sel=eig,upd=rule,phr=tpl` | `sel=random,upd=rule,phr=tpl` | 3 | +0.071 [+0.065, +0.077] | 48/0/0 | <0.001 | <0.001 |
| `sel=eig,upd=rule,phr=tpl` | `sel=random,upd=rule,phr=tpl` | 5 | +0.100 [+0.092, +0.108] | 48/0/0 | <0.001 | <0.001 |
| `sel=eig,upd=rule,phr=tpl` | `sel=random,upd=rule,phr=tpl` | 8 | +0.139 [+0.128, +0.150] | 48/0/0 | <0.001 | <0.001 |
| `sel=eig,upd=llm,phr=tpl` | `sel=max_entropy,upd=llm,phr=tpl` | 3 | +0.000 [+0.000, +0.000] | 0/48/0 | 1.000 | 1.000 |
| `sel=eig,upd=llm,phr=tpl` | `sel=max_entropy,upd=llm,phr=tpl` | 5 | +0.000 [+0.000, +0.000] | 0/48/0 | 1.000 | 1.000 |
| `sel=eig,upd=llm,phr=tpl` | `sel=max_entropy,upd=llm,phr=tpl` | 8 | +0.000 [-0.000, +0.001] | 3/41/4 | 1.000 | 1.000 |
| `sel=eig,upd=rule,phr=tpl` | `sel=max_entropy,upd=rule,phr=tpl` | 3 | +0.000 [+0.000, +0.000] | 0/48/0 | 1.000 | 1.000 |
| `sel=eig,upd=rule,phr=tpl` | `sel=max_entropy,upd=rule,phr=tpl` | 5 | +0.000 [+0.000, +0.000] | 0/48/0 | 1.000 | 1.000 |
| `sel=eig,upd=rule,phr=tpl` | `sel=max_entropy,upd=rule,phr=tpl` | 8 | -0.003 [-0.007, +0.002] | 8/25/15 | 0.234 | 1.000 |
| `sel=eig_mc,upd=llm,phr=tpl` | `sel=eig,upd=llm,phr=tpl` | 5 | +0.013 [+0.008, +0.018] | 33/0/15 | <0.001 | <0.001 |
| `sel=eig_mc,upd=llm,phr=tpl` | `sel=evoi,upd=llm,phr=tpl` | 5 | +0.041 [+0.034, +0.047] | 48/0/0 | <0.001 | <0.001 |
| `sel=fixed,upd=llm,phr=tpl` | `sel=fixed,upd=rule,phr=tpl` | 3 | +0.025 [+0.020, +0.031] | 46/0/2 | <0.001 | <0.001 |
| `sel=fixed,upd=llm,phr=tpl` | `sel=fixed,upd=rule,phr=tpl` | 5 | +0.047 [+0.039, +0.054] | 47/0/1 | <0.001 | <0.001 |
| `sel=fixed,upd=llm,phr=tpl` | `sel=fixed,upd=rule,phr=tpl` | 8 | +0.056 [+0.044, +0.068] | 45/0/3 | <0.001 | <0.001 |
| `sel=random,upd=llm,phr=tpl` | `sel=random,upd=rule,phr=tpl` | 3 | +0.012 [+0.006, +0.019] | 34/0/14 | 0.001 | 0.022 |
| `sel=random,upd=llm,phr=tpl` | `sel=random,upd=rule,phr=tpl` | 5 | +0.021 [+0.012, +0.029] | 38/0/10 | <0.001 | <0.001 |
| `sel=random,upd=llm,phr=tpl` | `sel=random,upd=rule,phr=tpl` | 8 | +0.033 [+0.024, +0.042] | 41/0/7 | <0.001 | <0.001 |
| `sel=max_entropy,upd=llm,phr=tpl` | `sel=max_entropy,upd=rule,phr=tpl` | 3 | +0.005 [-0.000, +0.010] | 32/0/16 | 0.065 | 0.849 |
| `sel=max_entropy,upd=llm,phr=tpl` | `sel=max_entropy,upd=rule,phr=tpl` | 5 | +0.006 [-0.003, +0.016] | 24/0/24 | 0.336 | 1.000 |
| `sel=max_entropy,upd=llm,phr=tpl` | `sel=max_entropy,upd=rule,phr=tpl` | 8 | +0.037 [+0.025, +0.050] | 39/0/9 | <0.001 | <0.001 |
| `sel=eig,upd=llm,phr=tpl` | `sel=eig,upd=rule,phr=tpl` | 3 | +0.005 [-0.000, +0.010] | 32/0/16 | 0.065 | 0.849 |
| `sel=eig,upd=llm,phr=tpl` | `sel=eig,upd=rule,phr=tpl` | 5 | +0.006 [-0.003, +0.016] | 24/0/24 | 0.336 | 1.000 |
| `sel=eig,upd=llm,phr=tpl` | `sel=eig,upd=rule,phr=tpl` | 8 | +0.040 [+0.026, +0.054] | 38/0/10 | <0.001 | <0.001 |
| `sel=evoi,upd=llm,phr=tpl` | `sel=evoi,upd=rule,phr=tpl` | 3 | +0.012 [+0.005, +0.019] | 35/0/13 | 0.002 | 0.022 |
| `sel=evoi,upd=llm,phr=tpl` | `sel=evoi,upd=rule,phr=tpl` | 5 | +0.029 [+0.019, +0.040] | 38/0/10 | <0.001 | <0.001 |
| `sel=evoi,upd=llm,phr=tpl` | `sel=evoi,upd=rule,phr=tpl` | 8 | +0.058 [+0.042, +0.076] | 41/0/7 | <0.001 | <0.001 |

### importance_mass (higher is better)

| A | B | K | A − B [95 % CI] | W/T/L | p | p (Holm) |
|---|---|---|---|---|---|---|
| `sel=evoi,upd=llm,phr=tpl` | `sel=eig,upd=llm,phr=tpl` | 3 | +0.000 [+0.000, +0.000] | 0/48/0 | 1.000 | 1.000 |
| `sel=evoi,upd=llm,phr=tpl` | `sel=eig,upd=llm,phr=tpl` | 5 | +0.000 [+0.000, +0.000] | 0/48/0 | 1.000 | 1.000 |
| `sel=evoi,upd=llm,phr=tpl` | `sel=eig,upd=llm,phr=tpl` | 8 | +0.000 [+0.000, +0.000] | 0/48/0 | 1.000 | 1.000 |
| `sel=evoi,upd=rule,phr=tpl` | `sel=eig,upd=rule,phr=tpl` | 3 | +0.000 [-0.001, +0.001] | 8/32/8 | 0.706 | 1.000 |
| `sel=evoi,upd=rule,phr=tpl` | `sel=eig,upd=rule,phr=tpl` | 5 | +0.002 [+0.000, +0.004] | 14/29/5 | 0.029 | 0.839 |
| `sel=evoi,upd=rule,phr=tpl` | `sel=eig,upd=rule,phr=tpl` | 8 | +0.002 [-0.001, +0.004] | 13/23/12 | 0.581 | 1.000 |
| `sel=eig,upd=llm,phr=tpl` | `sel=fixed,upd=llm,phr=tpl` | 3 | +0.000 [+0.000, +0.000] | 0/48/0 | 1.000 | 1.000 |
| `sel=eig,upd=llm,phr=tpl` | `sel=fixed,upd=llm,phr=tpl` | 5 | +0.000 [+0.000, +0.000] | 0/48/0 | 1.000 | 1.000 |
| `sel=eig,upd=llm,phr=tpl` | `sel=fixed,upd=llm,phr=tpl` | 8 | +0.000 [+0.000, +0.000] | 0/48/0 | 1.000 | 1.000 |
| `sel=eig,upd=llm,phr=tpl` | `sel=random,upd=llm,phr=tpl` | 3 | -0.028 [-0.034, -0.023] | 1/0/47 | <0.001 | <0.001 |
| `sel=eig,upd=llm,phr=tpl` | `sel=random,upd=llm,phr=tpl` | 5 | -0.049 [-0.056, -0.042] | 0/0/48 | <0.001 | <0.001 |
| `sel=eig,upd=llm,phr=tpl` | `sel=random,upd=llm,phr=tpl` | 8 | -0.082 [-0.092, -0.073] | 0/0/48 | <0.001 | <0.001 |
| `sel=eig,upd=rule,phr=tpl` | `sel=fixed,upd=rule,phr=tpl` | 3 | -0.001 [-0.002, +0.000] | 7/32/9 | 0.464 | 1.000 |
| `sel=eig,upd=rule,phr=tpl` | `sel=fixed,upd=rule,phr=tpl` | 5 | -0.000 [-0.002, +0.001] | 7/29/12 | 0.651 | 1.000 |
| `sel=eig,upd=rule,phr=tpl` | `sel=fixed,upd=rule,phr=tpl` | 8 | -0.002 [-0.004, +0.000] | 12/22/14 | 0.316 | 1.000 |
| `sel=eig,upd=rule,phr=tpl` | `sel=random,upd=rule,phr=tpl` | 3 | -0.015 [-0.017, -0.012] | 0/1/47 | <0.001 | <0.001 |
| `sel=eig,upd=rule,phr=tpl` | `sel=random,upd=rule,phr=tpl` | 5 | -0.024 [-0.028, -0.021] | 1/1/46 | <0.001 | <0.001 |
| `sel=eig,upd=rule,phr=tpl` | `sel=random,upd=rule,phr=tpl` | 8 | -0.041 [-0.046, -0.035] | 2/0/46 | <0.001 | <0.001 |
| `sel=eig,upd=llm,phr=tpl` | `sel=max_entropy,upd=llm,phr=tpl` | 3 | +0.000 [+0.000, +0.000] | 0/48/0 | 1.000 | 1.000 |
| `sel=eig,upd=llm,phr=tpl` | `sel=max_entropy,upd=llm,phr=tpl` | 5 | +0.000 [+0.000, +0.000] | 0/48/0 | 1.000 | 1.000 |
| `sel=eig,upd=llm,phr=tpl` | `sel=max_entropy,upd=llm,phr=tpl` | 8 | +0.000 [+0.000, +0.000] | 0/48/0 | 1.000 | 1.000 |
| `sel=eig,upd=rule,phr=tpl` | `sel=max_entropy,upd=rule,phr=tpl` | 3 | +0.000 [+0.000, +0.000] | 0/48/0 | 1.000 | 1.000 |
| `sel=eig,upd=rule,phr=tpl` | `sel=max_entropy,upd=rule,phr=tpl` | 5 | +0.000 [+0.000, +0.000] | 0/48/0 | 1.000 | 1.000 |
| `sel=eig,upd=rule,phr=tpl` | `sel=max_entropy,upd=rule,phr=tpl` | 8 | +0.000 [-0.000, +0.000] | 1/46/1 | 1.000 | 1.000 |
| `sel=eig_mc,upd=llm,phr=tpl` | `sel=eig,upd=llm,phr=tpl` | 5 | +0.000 [+0.000, +0.000] | 0/48/0 | 1.000 | 1.000 |
| `sel=eig_mc,upd=llm,phr=tpl` | `sel=evoi,upd=llm,phr=tpl` | 5 | +0.000 [+0.000, +0.000] | 0/48/0 | 1.000 | 1.000 |
| `sel=fixed,upd=llm,phr=tpl` | `sel=fixed,upd=rule,phr=tpl` | 3 | -0.000 [-0.002, +0.001] | 4/40/4 | 0.641 | 1.000 |
| `sel=fixed,upd=llm,phr=tpl` | `sel=fixed,upd=rule,phr=tpl` | 5 | -0.000 [-0.002, +0.001] | 5/37/6 | 0.831 | 1.000 |
| `sel=fixed,upd=llm,phr=tpl` | `sel=fixed,upd=rule,phr=tpl` | 8 | -0.004 [-0.006, -0.001] | 4/32/12 | 0.008 | 0.237 |
| `sel=random,upd=llm,phr=tpl` | `sel=random,upd=rule,phr=tpl` | 3 | +0.014 [+0.008, +0.019] | 38/0/10 | <0.001 | <0.001 |
| `sel=random,upd=llm,phr=tpl` | `sel=random,upd=rule,phr=tpl` | 5 | +0.025 [+0.018, +0.031] | 41/0/7 | <0.001 | <0.001 |
| `sel=random,upd=llm,phr=tpl` | `sel=random,upd=rule,phr=tpl` | 8 | +0.039 [+0.031, +0.048] | 42/0/6 | <0.001 | <0.001 |
| `sel=max_entropy,upd=llm,phr=tpl` | `sel=max_entropy,upd=rule,phr=tpl` | 3 | +0.000 [-0.001, +0.001] | 8/33/7 | 0.890 | 1.000 |
| `sel=max_entropy,upd=llm,phr=tpl` | `sel=max_entropy,upd=rule,phr=tpl` | 5 | -0.000 [-0.001, +0.001] | 9/30/9 | 0.932 | 1.000 |
| `sel=max_entropy,upd=llm,phr=tpl` | `sel=max_entropy,upd=rule,phr=tpl` | 8 | -0.002 [-0.004, +0.000] | 8/25/15 | 0.086 | 1.000 |
| `sel=eig,upd=llm,phr=tpl` | `sel=eig,upd=rule,phr=tpl` | 3 | +0.000 [-0.001, +0.001] | 8/33/7 | 0.890 | 1.000 |
| `sel=eig,upd=llm,phr=tpl` | `sel=eig,upd=rule,phr=tpl` | 5 | -0.000 [-0.001, +0.001] | 9/30/9 | 0.932 | 1.000 |
| `sel=eig,upd=llm,phr=tpl` | `sel=eig,upd=rule,phr=tpl` | 8 | -0.002 [-0.004, +0.000] | 8/25/15 | 0.080 | 1.000 |
| `sel=evoi,upd=llm,phr=tpl` | `sel=evoi,upd=rule,phr=tpl` | 3 | +0.000 [-0.001, +0.001] | 4/41/3 | 0.812 | 1.000 |
| `sel=evoi,upd=llm,phr=tpl` | `sel=evoi,upd=rule,phr=tpl` | 5 | -0.002 [-0.004, -0.001] | 3/35/10 | 0.010 | 0.315 |
| `sel=evoi,upd=llm,phr=tpl` | `sel=evoi,upd=rule,phr=tpl` | 8 | -0.004 [-0.007, -0.001] | 2/32/14 | 0.006 | 0.201 |

### hit@1 (higher is better)

| A | B | K | A − B [95 % CI] | W/T/L | p | p (Holm) |
|---|---|---|---|---|---|---|
| `sel=evoi,upd=llm,phr=tpl` | `sel=eig,upd=llm,phr=tpl` | 3 | -0.008 [-0.108, +0.092] | 4/38/6 | 0.883 | 1.000 |
| `sel=evoi,upd=llm,phr=tpl` | `sel=eig,upd=llm,phr=tpl` | 5 | +0.004 [-0.067, +0.083] | 2/42/4 | 1.000 | 1.000 |
| `sel=evoi,upd=llm,phr=tpl` | `sel=eig,upd=llm,phr=tpl` | 8 | -0.008 [-0.121, +0.104] | 4/38/6 | 0.844 | 1.000 |
| `sel=evoi,upd=rule,phr=tpl` | `sel=eig,upd=rule,phr=tpl` | 3 | -0.075 [-0.200, +0.046] | 4/36/8 | 0.303 | 1.000 |
| `sel=evoi,upd=rule,phr=tpl` | `sel=eig,upd=rule,phr=tpl` | 5 | -0.013 [-0.100, +0.083] | 3/39/6 | 0.941 | 1.000 |
| `sel=evoi,upd=rule,phr=tpl` | `sel=eig,upd=rule,phr=tpl` | 8 | -0.029 [-0.125, +0.067] | 5/36/7 | 0.523 | 1.000 |
| `sel=eig,upd=llm,phr=tpl` | `sel=fixed,upd=llm,phr=tpl` | 3 | +0.092 [+0.025, +0.175] | 6/42/0 | 0.031 | 1.000 |
| `sel=eig,upd=llm,phr=tpl` | `sel=fixed,upd=llm,phr=tpl` | 5 | +0.125 [+0.004, +0.246] | 10/35/3 | 0.032 | 1.000 |
| `sel=eig,upd=llm,phr=tpl` | `sel=fixed,upd=llm,phr=tpl` | 8 | -0.050 [-0.179, +0.079] | 6/32/10 | 0.459 | 1.000 |
| `sel=eig,upd=llm,phr=tpl` | `sel=random,upd=llm,phr=tpl` | 3 | +0.087 [+0.004, +0.183] | 8/36/4 | 0.109 | 1.000 |
| `sel=eig,upd=llm,phr=tpl` | `sel=random,upd=llm,phr=tpl` | 5 | +0.154 [+0.050, +0.267] | 12/31/5 | 0.016 | 0.608 |
| `sel=eig,upd=llm,phr=tpl` | `sel=random,upd=llm,phr=tpl` | 8 | +0.183 [+0.088, +0.288] | 15/30/3 | 0.001 | 0.052 |
| `sel=eig,upd=rule,phr=tpl` | `sel=fixed,upd=rule,phr=tpl` | 3 | +0.137 [+0.046, +0.238] | 9/37/2 | 0.011 | 0.419 |
| `sel=eig,upd=rule,phr=tpl` | `sel=fixed,upd=rule,phr=tpl` | 5 | +0.163 [+0.037, +0.288] | 12/34/2 | 0.035 | 1.000 |
| `sel=eig,upd=rule,phr=tpl` | `sel=fixed,upd=rule,phr=tpl` | 8 | -0.008 [-0.117, +0.104] | 6/34/8 | 0.799 | 1.000 |
| `sel=eig,upd=rule,phr=tpl` | `sel=random,upd=rule,phr=tpl` | 3 | +0.125 [+0.033, +0.225] | 9/36/3 | 0.014 | 0.538 |
| `sel=eig,upd=rule,phr=tpl` | `sel=random,upd=rule,phr=tpl` | 5 | +0.167 [+0.071, +0.271] | 13/31/4 | 0.004 | 0.145 |
| `sel=eig,upd=rule,phr=tpl` | `sel=random,upd=rule,phr=tpl` | 8 | +0.129 [+0.033, +0.233] | 13/25/10 | 0.024 | 0.855 |
| `sel=eig,upd=llm,phr=tpl` | `sel=max_entropy,upd=llm,phr=tpl` | 3 | +0.000 [+0.000, +0.000] | 0/48/0 | 1.000 | 1.000 |
| `sel=eig,upd=llm,phr=tpl` | `sel=max_entropy,upd=llm,phr=tpl` | 5 | +0.000 [+0.000, +0.000] | 0/48/0 | 1.000 | 1.000 |
| `sel=eig,upd=llm,phr=tpl` | `sel=max_entropy,upd=llm,phr=tpl` | 8 | +0.000 [+0.000, +0.000] | 0/48/0 | 1.000 | 1.000 |
| `sel=eig,upd=rule,phr=tpl` | `sel=max_entropy,upd=rule,phr=tpl` | 3 | +0.000 [+0.000, +0.000] | 0/48/0 | 1.000 | 1.000 |
| `sel=eig,upd=rule,phr=tpl` | `sel=max_entropy,upd=rule,phr=tpl` | 5 | +0.000 [+0.000, +0.000] | 0/48/0 | 1.000 | 1.000 |
| `sel=eig,upd=rule,phr=tpl` | `sel=max_entropy,upd=rule,phr=tpl` | 8 | -0.013 [-0.033, +0.000] | 0/46/2 | 0.500 | 1.000 |
| `sel=eig_mc,upd=llm,phr=tpl` | `sel=eig,upd=llm,phr=tpl` | 5 | +0.021 [-0.071, +0.117] | 4/40/4 | 0.766 | 1.000 |
| `sel=eig_mc,upd=llm,phr=tpl` | `sel=evoi,upd=llm,phr=tpl` | 5 | +0.017 [-0.088, +0.121] | 5/40/3 | 0.844 | 1.000 |
| `sel=fixed,upd=llm,phr=tpl` | `sel=fixed,upd=rule,phr=tpl` | 3 | +0.013 [-0.025, +0.062] | 2/44/2 | 1.000 | 1.000 |
| `sel=fixed,upd=llm,phr=tpl` | `sel=fixed,upd=rule,phr=tpl` | 5 | +0.017 [-0.029, +0.075] | 2/43/3 | 0.750 | 1.000 |
| `sel=fixed,upd=llm,phr=tpl` | `sel=fixed,upd=rule,phr=tpl` | 8 | +0.071 [-0.017, +0.167] | 10/34/4 | 0.156 | 1.000 |
| `sel=random,upd=llm,phr=tpl` | `sel=random,upd=rule,phr=tpl` | 3 | +0.004 [-0.025, +0.037] | 4/39/5 | 0.699 | 1.000 |
| `sel=random,upd=llm,phr=tpl` | `sel=random,upd=rule,phr=tpl` | 5 | -0.008 [-0.046, +0.029] | 5/35/8 | 0.833 | 1.000 |
| `sel=random,upd=llm,phr=tpl` | `sel=random,upd=rule,phr=tpl` | 8 | -0.025 [-0.058, +0.013] | 4/34/10 | 0.186 | 1.000 |
| `sel=max_entropy,upd=llm,phr=tpl` | `sel=max_entropy,upd=rule,phr=tpl` | 3 | -0.033 [-0.075, +0.000] | 0/45/3 | 0.250 | 1.000 |
| `sel=max_entropy,upd=llm,phr=tpl` | `sel=max_entropy,upd=rule,phr=tpl` | 5 | -0.021 [-0.054, +0.004] | 1/44/3 | 0.375 | 1.000 |
| `sel=max_entropy,upd=llm,phr=tpl` | `sel=max_entropy,upd=rule,phr=tpl` | 8 | +0.017 [-0.067, +0.100] | 6/38/4 | 0.736 | 1.000 |
| `sel=eig,upd=llm,phr=tpl` | `sel=eig,upd=rule,phr=tpl` | 3 | -0.033 [-0.075, +0.000] | 0/45/3 | 0.250 | 1.000 |
| `sel=eig,upd=llm,phr=tpl` | `sel=eig,upd=rule,phr=tpl` | 5 | -0.021 [-0.054, +0.004] | 1/44/3 | 0.375 | 1.000 |
| `sel=eig,upd=llm,phr=tpl` | `sel=eig,upd=rule,phr=tpl` | 8 | +0.029 [-0.050, +0.108] | 7/37/4 | 0.474 | 1.000 |
| `sel=evoi,upd=llm,phr=tpl` | `sel=evoi,upd=rule,phr=tpl` | 3 | +0.033 [-0.017, +0.104] | 2/45/1 | 0.500 | 1.000 |
| `sel=evoi,upd=llm,phr=tpl` | `sel=evoi,upd=rule,phr=tpl` | 5 | -0.004 [-0.079, +0.067] | 4/41/3 | 0.984 | 1.000 |
| `sel=evoi,upd=llm,phr=tpl` | `sel=evoi,upd=rule,phr=tpl` | 8 | +0.050 [-0.017, +0.125] | 6/40/2 | 0.258 | 1.000 |

### map_accuracy (higher is better)

| A | B | K | A − B [95 % CI] | W/T/L | p | p (Holm) |
|---|---|---|---|---|---|---|
| `sel=evoi,upd=llm,phr=tpl` | `sel=eig,upd=llm,phr=tpl` | 3 | -0.052 [-0.065, -0.040] | 3/8/37 | <0.001 | <0.001 |
| `sel=evoi,upd=llm,phr=tpl` | `sel=eig,upd=llm,phr=tpl` | 5 | -0.077 [-0.095, -0.060] | 2/6/40 | <0.001 | <0.001 |
| `sel=evoi,upd=llm,phr=tpl` | `sel=eig,upd=llm,phr=tpl` | 8 | -0.132 [-0.154, -0.110] | 1/2/45 | <0.001 | <0.001 |
| `sel=evoi,upd=rule,phr=tpl` | `sel=eig,upd=rule,phr=tpl` | 3 | -0.056 [-0.070, -0.043] | 1/10/37 | <0.001 | <0.001 |
| `sel=evoi,upd=rule,phr=tpl` | `sel=eig,upd=rule,phr=tpl` | 5 | -0.094 [-0.112, -0.077] | 1/5/42 | <0.001 | <0.001 |
| `sel=evoi,upd=rule,phr=tpl` | `sel=eig,upd=rule,phr=tpl` | 8 | -0.143 [-0.169, -0.118] | 2/0/46 | <0.001 | <0.001 |
| `sel=eig,upd=llm,phr=tpl` | `sel=fixed,upd=llm,phr=tpl` | 3 | +0.023 [+0.006, +0.040] | 18/22/8 | 0.031 | 0.278 |
| `sel=eig,upd=llm,phr=tpl` | `sel=fixed,upd=llm,phr=tpl` | 5 | +0.027 [-0.001, +0.056] | 24/5/19 | 0.086 | 0.685 |
| `sel=eig,upd=llm,phr=tpl` | `sel=fixed,upd=llm,phr=tpl` | 8 | +0.036 [+0.005, +0.065] | 28/5/15 | 0.019 | 0.230 |
| `sel=eig,upd=llm,phr=tpl` | `sel=random,upd=llm,phr=tpl` | 3 | +0.096 [+0.084, +0.108] | 47/0/1 | <0.001 | <0.001 |
| `sel=eig,upd=llm,phr=tpl` | `sel=random,upd=llm,phr=tpl` | 5 | +0.127 [+0.108, +0.145] | 47/1/0 | <0.001 | <0.001 |
| `sel=eig,upd=llm,phr=tpl` | `sel=random,upd=llm,phr=tpl` | 8 | +0.199 [+0.175, +0.221] | 48/0/0 | <0.001 | <0.001 |
| `sel=eig,upd=rule,phr=tpl` | `sel=fixed,upd=rule,phr=tpl` | 3 | +0.031 [+0.014, +0.048] | 24/13/11 | 0.001 | 0.022 |
| `sel=eig,upd=rule,phr=tpl` | `sel=fixed,upd=rule,phr=tpl` | 5 | +0.051 [+0.025, +0.076] | 28/9/11 | <0.001 | 0.015 |
| `sel=eig,upd=rule,phr=tpl` | `sel=fixed,upd=rule,phr=tpl` | 8 | +0.043 [+0.015, +0.069] | 30/4/14 | 0.003 | 0.062 |
| `sel=eig,upd=rule,phr=tpl` | `sel=random,upd=rule,phr=tpl` | 3 | +0.092 [+0.081, +0.104] | 48/0/0 | <0.001 | <0.001 |
| `sel=eig,upd=rule,phr=tpl` | `sel=random,upd=rule,phr=tpl` | 5 | +0.134 [+0.115, +0.152] | 47/0/1 | <0.001 | <0.001 |
| `sel=eig,upd=rule,phr=tpl` | `sel=random,upd=rule,phr=tpl` | 8 | +0.185 [+0.159, +0.210] | 47/0/1 | <0.001 | <0.001 |
| `sel=eig,upd=llm,phr=tpl` | `sel=max_entropy,upd=llm,phr=tpl` | 3 | +0.000 [+0.000, +0.000] | 0/48/0 | 1.000 | 1.000 |
| `sel=eig,upd=llm,phr=tpl` | `sel=max_entropy,upd=llm,phr=tpl` | 5 | +0.000 [+0.000, +0.000] | 0/48/0 | 1.000 | 1.000 |
| `sel=eig,upd=llm,phr=tpl` | `sel=max_entropy,upd=llm,phr=tpl` | 8 | +0.000 [-0.002, +0.004] | 2/43/3 | 0.875 | 1.000 |
| `sel=eig,upd=rule,phr=tpl` | `sel=max_entropy,upd=rule,phr=tpl` | 3 | +0.000 [+0.000, +0.000] | 0/48/0 | 1.000 | 1.000 |
| `sel=eig,upd=rule,phr=tpl` | `sel=max_entropy,upd=rule,phr=tpl` | 5 | +0.000 [+0.000, +0.000] | 0/48/0 | 1.000 | 1.000 |
| `sel=eig,upd=rule,phr=tpl` | `sel=max_entropy,upd=rule,phr=tpl` | 8 | -0.007 [-0.017, +0.002] | 6/32/10 | 0.178 | 1.000 |
| `sel=eig_mc,upd=llm,phr=tpl` | `sel=eig,upd=llm,phr=tpl` | 5 | -0.020 [-0.035, -0.005] | 10/12/26 | 0.021 | 0.233 |
| `sel=eig_mc,upd=llm,phr=tpl` | `sel=evoi,upd=llm,phr=tpl` | 5 | +0.057 [+0.038, +0.076] | 32/8/8 | <0.001 | <0.001 |
| `sel=fixed,upd=llm,phr=tpl` | `sel=fixed,upd=rule,phr=tpl` | 3 | +0.018 [+0.011, +0.026] | 26/19/3 | <0.001 | 0.001 |
| `sel=fixed,upd=llm,phr=tpl` | `sel=fixed,upd=rule,phr=tpl` | 5 | +0.037 [+0.027, +0.048] | 35/11/2 | <0.001 | <0.001 |
| `sel=fixed,upd=llm,phr=tpl` | `sel=fixed,upd=rule,phr=tpl` | 8 | +0.053 [+0.038, +0.068] | 36/8/4 | <0.001 | <0.001 |
| `sel=random,upd=llm,phr=tpl` | `sel=random,upd=rule,phr=tpl` | 3 | +0.006 [-0.004, +0.016] | 26/5/17 | 0.312 | 1.000 |
| `sel=random,upd=llm,phr=tpl` | `sel=random,upd=rule,phr=tpl` | 5 | +0.021 [+0.008, +0.033] | 30/4/14 | 0.006 | 0.088 |
| `sel=random,upd=llm,phr=tpl` | `sel=random,upd=rule,phr=tpl` | 8 | +0.031 [+0.017, +0.046] | 36/1/11 | <0.001 | 0.004 |
| `sel=max_entropy,upd=llm,phr=tpl` | `sel=max_entropy,upd=rule,phr=tpl` | 3 | +0.010 [+0.004, +0.016] | 14/30/4 | 0.006 | 0.088 |
| `sel=max_entropy,upd=llm,phr=tpl` | `sel=max_entropy,upd=rule,phr=tpl` | 5 | +0.014 [+0.004, +0.024] | 17/26/5 | 0.005 | 0.088 |
| `sel=max_entropy,upd=llm,phr=tpl` | `sel=max_entropy,upd=rule,phr=tpl` | 8 | +0.038 [+0.024, +0.054] | 25/21/2 | <0.001 | <0.001 |
| `sel=eig,upd=llm,phr=tpl` | `sel=eig,upd=rule,phr=tpl` | 3 | +0.010 [+0.004, +0.016] | 14/30/4 | 0.006 | 0.088 |
| `sel=eig,upd=llm,phr=tpl` | `sel=eig,upd=rule,phr=tpl` | 5 | +0.014 [+0.004, +0.024] | 17/26/5 | 0.005 | 0.088 |
| `sel=eig,upd=llm,phr=tpl` | `sel=eig,upd=rule,phr=tpl` | 8 | +0.045 [+0.030, +0.061] | 28/19/1 | <0.001 | <0.001 |
| `sel=evoi,upd=llm,phr=tpl` | `sel=evoi,upd=rule,phr=tpl` | 3 | +0.014 [+0.003, +0.025] | 17/23/8 | 0.025 | 0.254 |
| `sel=evoi,upd=llm,phr=tpl` | `sel=evoi,upd=rule,phr=tpl` | 5 | +0.031 [+0.016, +0.047] | 26/17/5 | <0.001 | 0.004 |
| `sel=evoi,upd=llm,phr=tpl` | `sel=evoi,upd=rule,phr=tpl` | 8 | +0.057 [+0.037, +0.078] | 34/9/5 | <0.001 | <0.001 |

### log_loss (lower is better)

| A | B | K | A − B [95 % CI] | W/T/L | p | p (Holm) |
|---|---|---|---|---|---|---|
| `sel=evoi,upd=llm,phr=tpl` | `sel=eig,upd=llm,phr=tpl` | 3 | +0.140 [+0.119, +0.160] | 3/0/45 | <0.001 | <0.001 |
| `sel=evoi,upd=llm,phr=tpl` | `sel=eig,upd=llm,phr=tpl` | 5 | +0.181 [+0.162, +0.202] | 1/0/47 | <0.001 | <0.001 |
| `sel=evoi,upd=llm,phr=tpl` | `sel=eig,upd=llm,phr=tpl` | 8 | +0.298 [+0.270, +0.327] | 0/0/48 | <0.001 | <0.001 |
| `sel=evoi,upd=rule,phr=tpl` | `sel=eig,upd=rule,phr=tpl` | 3 | +0.160 [+0.133, +0.185] | 3/0/45 | <0.001 | <0.001 |
| `sel=evoi,upd=rule,phr=tpl` | `sel=eig,upd=rule,phr=tpl` | 5 | +0.262 [+0.227, +0.301] | 0/0/48 | <0.001 | <0.001 |
| `sel=evoi,upd=rule,phr=tpl` | `sel=eig,upd=rule,phr=tpl` | 8 | +0.377 [+0.326, +0.430] | 0/0/48 | <0.001 | <0.001 |
| `sel=eig,upd=llm,phr=tpl` | `sel=fixed,upd=llm,phr=tpl` | 3 | -0.087 [-0.104, -0.069] | 42/0/6 | <0.001 | <0.001 |
| `sel=eig,upd=llm,phr=tpl` | `sel=fixed,upd=llm,phr=tpl` | 5 | -0.064 [-0.096, -0.031] | 37/0/11 | <0.001 | 0.003 |
| `sel=eig,upd=llm,phr=tpl` | `sel=fixed,upd=llm,phr=tpl` | 8 | -0.089 [-0.119, -0.057] | 38/0/10 | <0.001 | <0.001 |
| `sel=eig,upd=llm,phr=tpl` | `sel=random,upd=llm,phr=tpl` | 3 | -0.275 [-0.296, -0.254] | 48/0/0 | <0.001 | <0.001 |
| `sel=eig,upd=llm,phr=tpl` | `sel=random,upd=llm,phr=tpl` | 5 | -0.357 [-0.388, -0.327] | 48/0/0 | <0.001 | <0.001 |
| `sel=eig,upd=llm,phr=tpl` | `sel=random,upd=llm,phr=tpl` | 8 | -0.536 [-0.571, -0.501] | 48/0/0 | <0.001 | <0.001 |
| `sel=eig,upd=rule,phr=tpl` | `sel=fixed,upd=rule,phr=tpl` | 3 | -0.163 [-0.195, -0.133] | 45/0/3 | <0.001 | <0.001 |
| `sel=eig,upd=rule,phr=tpl` | `sel=fixed,upd=rule,phr=tpl` | 5 | -0.214 [-0.258, -0.171] | 45/0/3 | <0.001 | <0.001 |
| `sel=eig,upd=rule,phr=tpl` | `sel=fixed,upd=rule,phr=tpl` | 8 | -0.177 [-0.226, -0.128] | 42/0/6 | <0.001 | <0.001 |
| `sel=eig,upd=rule,phr=tpl` | `sel=random,upd=rule,phr=tpl` | 3 | -0.284 [-0.309, -0.258] | 48/0/0 | <0.001 | <0.001 |
| `sel=eig,upd=rule,phr=tpl` | `sel=random,upd=rule,phr=tpl` | 5 | -0.388 [-0.423, -0.353] | 48/0/0 | <0.001 | <0.001 |
| `sel=eig,upd=rule,phr=tpl` | `sel=random,upd=rule,phr=tpl` | 8 | -0.510 [-0.559, -0.461] | 48/0/0 | <0.001 | <0.001 |
| `sel=eig,upd=llm,phr=tpl` | `sel=max_entropy,upd=llm,phr=tpl` | 3 | +0.000 [+0.000, +0.000] | 0/48/0 | 1.000 | 1.000 |
| `sel=eig,upd=llm,phr=tpl` | `sel=max_entropy,upd=llm,phr=tpl` | 5 | +0.000 [+0.000, +0.000] | 0/48/0 | 1.000 | 1.000 |
| `sel=eig,upd=llm,phr=tpl` | `sel=max_entropy,upd=llm,phr=tpl` | 8 | -0.001 [-0.005, +0.001] | 4/41/3 | 0.812 | 1.000 |
| `sel=eig,upd=rule,phr=tpl` | `sel=max_entropy,upd=rule,phr=tpl` | 3 | +0.000 [+0.000, +0.000] | 0/48/0 | 1.000 | 1.000 |
| `sel=eig,upd=rule,phr=tpl` | `sel=max_entropy,upd=rule,phr=tpl` | 5 | +0.000 [+0.000, +0.000] | 0/48/0 | 1.000 | 1.000 |
| `sel=eig,upd=rule,phr=tpl` | `sel=max_entropy,upd=rule,phr=tpl` | 8 | +0.015 [-0.004, +0.035] | 11/25/12 | 0.200 | 1.000 |
| `sel=eig_mc,upd=llm,phr=tpl` | `sel=eig,upd=llm,phr=tpl` | 5 | +0.047 [+0.029, +0.066] | 11/0/37 | <0.001 | <0.001 |
| `sel=eig_mc,upd=llm,phr=tpl` | `sel=evoi,upd=llm,phr=tpl` | 5 | -0.134 [-0.157, -0.112] | 45/0/3 | <0.001 | <0.001 |
| `sel=fixed,upd=llm,phr=tpl` | `sel=fixed,upd=rule,phr=tpl` | 3 | -0.104 [-0.132, -0.077] | 46/0/2 | <0.001 | <0.001 |
| `sel=fixed,upd=llm,phr=tpl` | `sel=fixed,upd=rule,phr=tpl` | 5 | -0.184 [-0.223, -0.146] | 47/0/1 | <0.001 | <0.001 |
| `sel=fixed,upd=llm,phr=tpl` | `sel=fixed,upd=rule,phr=tpl` | 8 | -0.221 [-0.272, -0.172] | 45/0/3 | <0.001 | <0.001 |
| `sel=random,upd=llm,phr=tpl` | `sel=random,upd=rule,phr=tpl` | 3 | -0.036 [-0.059, -0.013] | 30/0/18 | 0.011 | 0.116 |
| `sel=random,upd=llm,phr=tpl` | `sel=random,upd=rule,phr=tpl` | 5 | -0.064 [-0.096, -0.034] | 34/0/14 | <0.001 | 0.004 |
| `sel=random,upd=llm,phr=tpl` | `sel=random,upd=rule,phr=tpl` | 8 | -0.107 [-0.142, -0.073] | 40/0/8 | <0.001 | <0.001 |
| `sel=max_entropy,upd=llm,phr=tpl` | `sel=max_entropy,upd=rule,phr=tpl` | 3 | -0.027 [-0.051, -0.006] | 31/0/17 | 0.054 | 0.538 |
| `sel=max_entropy,upd=llm,phr=tpl` | `sel=max_entropy,upd=rule,phr=tpl` | 5 | -0.033 [-0.067, -0.003] | 24/0/24 | 0.204 | 1.000 |
| `sel=max_entropy,upd=llm,phr=tpl` | `sel=max_entropy,upd=rule,phr=tpl` | 8 | -0.116 [-0.159, -0.077] | 35/0/13 | <0.001 | <0.001 |
| `sel=eig,upd=llm,phr=tpl` | `sel=eig,upd=rule,phr=tpl` | 3 | -0.027 [-0.051, -0.006] | 31/0/17 | 0.054 | 0.538 |
| `sel=eig,upd=llm,phr=tpl` | `sel=eig,upd=rule,phr=tpl` | 5 | -0.033 [-0.067, -0.003] | 24/0/24 | 0.204 | 1.000 |
| `sel=eig,upd=llm,phr=tpl` | `sel=eig,upd=rule,phr=tpl` | 8 | -0.133 [-0.181, -0.086] | 33/0/15 | <0.001 | <0.001 |
| `sel=evoi,upd=llm,phr=tpl` | `sel=evoi,upd=rule,phr=tpl` | 3 | -0.047 [-0.079, -0.018] | 36/0/12 | <0.001 | 0.012 |
| `sel=evoi,upd=llm,phr=tpl` | `sel=evoi,upd=rule,phr=tpl` | 5 | -0.115 [-0.161, -0.071] | 37/0/11 | <0.001 | <0.001 |
| `sel=evoi,upd=llm,phr=tpl` | `sel=evoi,upd=rule,phr=tpl` | 8 | -0.211 [-0.280, -0.146] | 39/0/9 | <0.001 | <0.001 |

### violations (lower is better)

| A | B | K | A − B [95 % CI] | W/T/L | p | p (Holm) |
|---|---|---|---|---|---|---|
| `sel=evoi,upd=llm,phr=tpl` | `sel=eig,upd=llm,phr=tpl` | 3 | +0.025 [-0.308, +0.358] | 11/19/18 | 0.695 | 1.000 |
| `sel=evoi,upd=llm,phr=tpl` | `sel=eig,upd=llm,phr=tpl` | 5 | -0.142 [-0.367, +0.067] | 12/26/10 | 0.343 | 1.000 |
| `sel=evoi,upd=llm,phr=tpl` | `sel=eig,upd=llm,phr=tpl` | 8 | +0.108 [-0.179, +0.404] | 9/26/13 | 0.461 | 1.000 |
| `sel=evoi,upd=rule,phr=tpl` | `sel=eig,upd=rule,phr=tpl` | 3 | +0.104 [-0.225, +0.412] | 14/15/19 | 0.285 | 1.000 |
| `sel=evoi,upd=rule,phr=tpl` | `sel=eig,upd=rule,phr=tpl` | 5 | -0.229 [-0.521, +0.067] | 17/18/13 | 0.117 | 1.000 |
| `sel=evoi,upd=rule,phr=tpl` | `sel=eig,upd=rule,phr=tpl` | 8 | +0.071 [-0.167, +0.292] | 11/21/16 | 0.372 | 1.000 |
| `sel=eig,upd=llm,phr=tpl` | `sel=fixed,upd=llm,phr=tpl` | 3 | +0.996 [+0.654, +1.333] | 4/10/34 | <0.001 | <0.001 |
| `sel=eig,upd=llm,phr=tpl` | `sel=fixed,upd=llm,phr=tpl` | 5 | +1.429 [+1.108, +1.746] | 2/8/38 | <0.001 | <0.001 |
| `sel=eig,upd=llm,phr=tpl` | `sel=fixed,upd=llm,phr=tpl` | 8 | +0.375 [+0.117, +0.642] | 8/18/22 | 0.011 | 0.375 |
| `sel=eig,upd=llm,phr=tpl` | `sel=random,upd=llm,phr=tpl` | 3 | +0.317 [+0.046, +0.596] | 14/7/27 | 0.039 | 1.000 |
| `sel=eig,upd=llm,phr=tpl` | `sel=random,upd=llm,phr=tpl` | 5 | +0.508 [+0.238, +0.779] | 13/3/32 | 0.001 | 0.051 |
| `sel=eig,upd=llm,phr=tpl` | `sel=random,upd=llm,phr=tpl` | 8 | +0.333 [+0.046, +0.629] | 19/4/25 | 0.078 | 1.000 |
| `sel=eig,upd=rule,phr=tpl` | `sel=fixed,upd=rule,phr=tpl` | 3 | +0.842 [+0.513, +1.175] | 7/9/32 | <0.001 | <0.001 |
| `sel=eig,upd=rule,phr=tpl` | `sel=fixed,upd=rule,phr=tpl` | 5 | +1.275 [+0.971, +1.579] | 5/6/37 | <0.001 | <0.001 |
| `sel=eig,upd=rule,phr=tpl` | `sel=fixed,upd=rule,phr=tpl` | 8 | +0.275 [+0.033, +0.529] | 12/16/20 | 0.059 | 1.000 |
| `sel=eig,upd=rule,phr=tpl` | `sel=random,upd=rule,phr=tpl` | 3 | +0.175 [-0.100, +0.450] | 18/3/27 | 0.126 | 1.000 |
| `sel=eig,upd=rule,phr=tpl` | `sel=random,upd=rule,phr=tpl` | 5 | +0.462 [+0.196, +0.737] | 14/7/27 | 0.004 | 0.151 |
| `sel=eig,upd=rule,phr=tpl` | `sel=random,upd=rule,phr=tpl` | 8 | +0.088 [-0.167, +0.354] | 19/6/23 | 0.638 | 1.000 |
| `sel=eig,upd=llm,phr=tpl` | `sel=max_entropy,upd=llm,phr=tpl` | 3 | +0.000 [+0.000, +0.000] | 0/48/0 | 1.000 | 1.000 |
| `sel=eig,upd=llm,phr=tpl` | `sel=max_entropy,upd=llm,phr=tpl` | 5 | +0.000 [+0.000, +0.000] | 0/48/0 | 1.000 | 1.000 |
| `sel=eig,upd=llm,phr=tpl` | `sel=max_entropy,upd=llm,phr=tpl` | 8 | +0.008 [+0.000, +0.025] | 0/47/1 | 1.000 | 1.000 |
| `sel=eig,upd=rule,phr=tpl` | `sel=max_entropy,upd=rule,phr=tpl` | 3 | +0.000 [+0.000, +0.000] | 0/48/0 | 1.000 | 1.000 |
| `sel=eig,upd=rule,phr=tpl` | `sel=max_entropy,upd=rule,phr=tpl` | 5 | +0.000 [+0.000, +0.000] | 0/48/0 | 1.000 | 1.000 |
| `sel=eig,upd=rule,phr=tpl` | `sel=max_entropy,upd=rule,phr=tpl` | 8 | -0.021 [-0.071, +0.025] | 5/40/3 | 0.555 | 1.000 |
| `sel=eig_mc,upd=llm,phr=tpl` | `sel=eig,upd=llm,phr=tpl` | 5 | -0.342 [-0.600, -0.100] | 18/23/7 | 0.014 | 0.478 |
| `sel=eig_mc,upd=llm,phr=tpl` | `sel=evoi,upd=llm,phr=tpl` | 5 | -0.200 [-0.413, +0.017] | 17/24/7 | 0.093 | 1.000 |
| `sel=fixed,upd=llm,phr=tpl` | `sel=fixed,upd=rule,phr=tpl` | 3 | -0.137 [-0.271, -0.013] | 14/26/8 | 0.062 | 1.000 |
| `sel=fixed,upd=llm,phr=tpl` | `sel=fixed,upd=rule,phr=tpl` | 5 | -0.212 [-0.408, -0.033] | 16/22/10 | 0.045 | 1.000 |
| `sel=fixed,upd=llm,phr=tpl` | `sel=fixed,upd=rule,phr=tpl` | 8 | -0.108 [-0.254, +0.050] | 16/27/5 | 0.057 | 1.000 |
| `sel=random,upd=llm,phr=tpl` | `sel=random,upd=rule,phr=tpl` | 3 | -0.125 [-0.271, +0.025] | 25/6/17 | 0.120 | 1.000 |
| `sel=random,upd=llm,phr=tpl` | `sel=random,upd=rule,phr=tpl` | 5 | -0.104 [-0.254, +0.046] | 21/11/16 | 0.233 | 1.000 |
| `sel=random,upd=llm,phr=tpl` | `sel=random,upd=rule,phr=tpl` | 8 | -0.254 [-0.446, -0.067] | 26/7/15 | 0.020 | 0.655 |
| `sel=max_entropy,upd=llm,phr=tpl` | `sel=max_entropy,upd=rule,phr=tpl` | 3 | +0.017 [-0.179, +0.217] | 10/31/7 | 0.794 | 1.000 |
| `sel=max_entropy,upd=llm,phr=tpl` | `sel=max_entropy,upd=rule,phr=tpl` | 5 | -0.058 [-0.167, +0.033] | 9/35/4 | 0.268 | 1.000 |
| `sel=max_entropy,upd=llm,phr=tpl` | `sel=max_entropy,upd=rule,phr=tpl` | 8 | -0.037 [-0.200, +0.133] | 13/29/6 | 0.793 | 1.000 |
| `sel=eig,upd=llm,phr=tpl` | `sel=eig,upd=rule,phr=tpl` | 3 | +0.017 [-0.179, +0.217] | 10/31/7 | 0.794 | 1.000 |
| `sel=eig,upd=llm,phr=tpl` | `sel=eig,upd=rule,phr=tpl` | 5 | -0.058 [-0.167, +0.033] | 9/35/4 | 0.268 | 1.000 |
| `sel=eig,upd=llm,phr=tpl` | `sel=eig,upd=rule,phr=tpl` | 8 | -0.008 [-0.171, +0.163] | 12/29/7 | 0.984 | 1.000 |
| `sel=evoi,upd=llm,phr=tpl` | `sel=evoi,upd=rule,phr=tpl` | 3 | -0.062 [-0.204, +0.067] | 8/34/6 | 0.429 | 1.000 |
| `sel=evoi,upd=llm,phr=tpl` | `sel=evoi,upd=rule,phr=tpl` | 5 | +0.029 [-0.175, +0.225] | 8/28/12 | 0.626 | 1.000 |
| `sel=evoi,upd=llm,phr=tpl` | `sel=evoi,upd=rule,phr=tpl` | 8 | +0.029 [-0.125, +0.196] | 11/26/11 | 0.935 | 1.000 |

## Updater gap by answer style (H3, descriptive)

LLM − rule updater, final value, persona means (replicates averaged first) with 95 % bootstrap CIs over the personas of each style. No test.

### mass_on_truth

| selector | phraser | K | direct (n=12) | vague (n=12) | rambling (n=12) | indifferent (n=12) |
|---|---|---|---|---|---|---|
| `fixed` | `tpl` | 3 | +0.031 [+0.020, +0.044] | +0.028 [+0.014, +0.042] | +0.024 [+0.018, +0.030] | +0.018 [+0.016, +0.020] |
| `fixed` | `tpl` | 5 | +0.053 [+0.038, +0.069] | +0.042 [+0.025, +0.060] | +0.044 [+0.033, +0.055] | +0.049 [+0.035, +0.063] |
| `fixed` | `tpl` | 8 | +0.077 [+0.057, +0.098] | +0.026 [+0.002, +0.052] | +0.072 [+0.053, +0.090] | +0.051 [+0.033, +0.069] |
| `random` | `tpl` | 3 | +0.019 [+0.006, +0.032] | +0.004 [-0.008, +0.014] | +0.016 [+0.002, +0.029] | +0.010 [-0.002, +0.024] |
| `random` | `tpl` | 5 | +0.032 [+0.014, +0.052] | +0.012 [-0.003, +0.024] | +0.024 [+0.009, +0.039] | +0.015 [-0.002, +0.032] |
| `random` | `tpl` | 8 | +0.047 [+0.032, +0.064] | +0.025 [+0.012, +0.039] | +0.038 [+0.021, +0.056] | +0.022 [+0.003, +0.041] |
| `max_entropy` | `tpl` | 3 | +0.016 [+0.008, +0.027] | -0.014 [-0.021, -0.008] | +0.016 [+0.007, +0.026] | +0.001 [-0.006, +0.007] |
| `max_entropy` | `tpl` | 5 | +0.036 [+0.020, +0.054] | -0.027 [-0.037, -0.016] | +0.023 [+0.008, +0.038] | -0.008 [-0.017, +0.000] |
| `max_entropy` | `tpl` | 8 | +0.068 [+0.042, +0.097] | +0.026 [+0.009, +0.043] | +0.058 [+0.039, +0.077] | -0.004 [-0.014, +0.006] |
| `eig` | `tpl` | 3 | +0.016 [+0.008, +0.027] | -0.014 [-0.021, -0.008] | +0.016 [+0.007, +0.026] | +0.001 [-0.006, +0.007] |
| `eig` | `tpl` | 5 | +0.036 [+0.020, +0.054] | -0.027 [-0.037, -0.016] | +0.023 [+0.008, +0.038] | -0.008 [-0.017, +0.000] |
| `eig` | `tpl` | 8 | +0.075 [+0.046, +0.106] | +0.016 [-0.001, +0.035] | +0.071 [+0.051, +0.089] | -0.004 [-0.014, +0.006] |
| `evoi` | `tpl` | 3 | +0.024 [+0.013, +0.040] | -0.005 [-0.019, +0.009] | +0.025 [+0.012, +0.036] | +0.005 [-0.003, +0.012] |
| `evoi` | `tpl` | 5 | +0.055 [+0.034, +0.084] | +0.011 [-0.001, +0.024] | +0.047 [+0.029, +0.064] | +0.004 [-0.012, +0.017] |
| `evoi` | `tpl` | 8 | +0.112 [+0.081, +0.153] | +0.038 [+0.018, +0.059] | +0.079 [+0.051, +0.106] | +0.005 [-0.015, +0.023] |

### map_accuracy

| selector | phraser | K | direct (n=12) | vague (n=12) | rambling (n=12) | indifferent (n=12) |
|---|---|---|---|---|---|---|
| `fixed` | `tpl` | 3 | +0.021 [+0.005, +0.039] | +0.036 [+0.018, +0.054] | +0.011 [+0.001, +0.019] | +0.005 [+0.001, +0.008] |
| `fixed` | `tpl` | 5 | +0.039 [+0.017, +0.063] | +0.052 [+0.033, +0.074] | +0.024 [+0.008, +0.039] | +0.033 [+0.015, +0.052] |
| `fixed` | `tpl` | 8 | +0.063 [+0.038, +0.092] | +0.063 [+0.027, +0.101] | +0.051 [+0.019, +0.083] | +0.035 [+0.015, +0.055] |
| `random` | `tpl` | 3 | +0.012 [-0.008, +0.031] | +0.005 [-0.011, +0.021] | -0.002 [-0.024, +0.018] | +0.011 [-0.010, +0.035] |
| `random` | `tpl` | 5 | +0.033 [+0.011, +0.057] | +0.032 [+0.013, +0.054] | -0.004 [-0.027, +0.025] | +0.020 [-0.007, +0.049] |
| `random` | `tpl` | 8 | +0.039 [+0.024, +0.054] | +0.057 [+0.036, +0.080] | +0.006 [-0.023, +0.043] | +0.023 [-0.008, +0.056] |
| `max_entropy` | `tpl` | 3 | +0.017 [+0.004, +0.032] | +0.006 [-0.005, +0.020] | +0.017 [+0.004, +0.032] | +0.000 [-0.004, +0.004] |
| `max_entropy` | `tpl` | 5 | +0.025 [+0.010, +0.042] | +0.000 [-0.026, +0.020] | +0.030 [+0.007, +0.057] | +0.001 [-0.004, +0.007] |
| `max_entropy` | `tpl` | 8 | +0.031 [+0.013, +0.051] | +0.081 [+0.039, +0.121] | +0.032 [+0.007, +0.063] | +0.007 [+0.000, +0.015] |
| `eig` | `tpl` | 3 | +0.017 [+0.004, +0.032] | +0.006 [-0.005, +0.020] | +0.017 [+0.004, +0.032] | +0.000 [-0.004, +0.004] |
| `eig` | `tpl` | 5 | +0.025 [+0.010, +0.042] | +0.000 [-0.026, +0.020] | +0.030 [+0.007, +0.057] | +0.001 [-0.004, +0.007] |
| `eig` | `tpl` | 8 | +0.046 [+0.021, +0.071] | +0.064 [+0.023, +0.106] | +0.063 [+0.032, +0.094] | +0.007 [+0.000, +0.015] |
| `evoi` | `tpl` | 3 | +0.020 [+0.000, +0.046] | +0.002 [-0.023, +0.029] | +0.026 [+0.002, +0.049] | +0.006 [+0.000, +0.018] |
| `evoi` | `tpl` | 5 | +0.049 [+0.015, +0.095] | +0.031 [+0.012, +0.056] | +0.044 [+0.013, +0.073] | -0.000 [-0.014, +0.015] |
| `evoi` | `tpl` | 8 | +0.106 [+0.062, +0.162] | +0.075 [+0.049, +0.101] | +0.046 [+0.011, +0.080] | -0.001 [-0.020, +0.018] |

## Final belief vs regret (H4, descriptive)

Spearman correlation over episodes (persona × replicate) between a final belief metric and final regret; negative means a better belief goes with lower regret. Episodes of one persona are not independent, so no p-value.

| arm | K | episodes | zero regret | ρ(mass_on_truth, regret) | ρ(map_accuracy, regret) |
|---|---|---|---|---|---|
| `sel=fixed,upd=rule,phr=tpl` | 3 | 240 | 0.03 | -0.18 | -0.03 |
| `sel=fixed,upd=rule,phr=tpl` | 5 | 240 | 0.07 | -0.12 | -0.12 |
| `sel=fixed,upd=rule,phr=tpl` | 8 | 240 | 0.25 | -0.18 | -0.17 |
| `sel=fixed,upd=llm,phr=tpl` | 3 | 240 | 0.04 | -0.25 | -0.02 |
| `sel=fixed,upd=llm,phr=tpl` | 5 | 240 | 0.09 | -0.23 | -0.29 |
| `sel=fixed,upd=llm,phr=tpl` | 8 | 240 | 0.33 | -0.43 | -0.38 |
| `sel=random,upd=rule,phr=tpl` | 3 | 240 | 0.04 | -0.32 | -0.21 |
| `sel=random,upd=rule,phr=tpl` | 5 | 240 | 0.07 | -0.31 | -0.19 |
| `sel=random,upd=rule,phr=tpl` | 8 | 240 | 0.12 | -0.29 | -0.30 |
| `sel=random,upd=llm,phr=tpl` | 3 | 240 | 0.05 | -0.26 | -0.18 |
| `sel=random,upd=llm,phr=tpl` | 5 | 240 | 0.06 | -0.29 | -0.21 |
| `sel=random,upd=llm,phr=tpl` | 8 | 240 | 0.09 | -0.25 | -0.17 |
| `sel=max_entropy,upd=rule,phr=tpl` | 3 | 240 | 0.17 | -0.40 | -0.19 |
| `sel=max_entropy,upd=rule,phr=tpl` | 5 | 240 | 0.24 | -0.23 | -0.13 |
| `sel=max_entropy,upd=rule,phr=tpl` | 8 | 240 | 0.26 | -0.36 | -0.38 |
| `sel=max_entropy,upd=llm,phr=tpl` | 3 | 240 | 0.13 | -0.47 | -0.22 |
| `sel=max_entropy,upd=llm,phr=tpl` | 5 | 240 | 0.22 | -0.34 | -0.21 |
| `sel=max_entropy,upd=llm,phr=tpl` | 8 | 240 | 0.28 | -0.35 | -0.08 |
| `sel=eig,upd=rule,phr=tpl` | 3 | 240 | 0.17 | -0.40 | -0.19 |
| `sel=eig,upd=rule,phr=tpl` | 5 | 240 | 0.24 | -0.23 | -0.13 |
| `sel=eig,upd=rule,phr=tpl` | 8 | 240 | 0.25 | -0.30 | -0.29 |
| `sel=eig,upd=llm,phr=tpl` | 3 | 240 | 0.13 | -0.47 | -0.22 |
| `sel=eig,upd=llm,phr=tpl` | 5 | 240 | 0.22 | -0.34 | -0.21 |
| `sel=eig,upd=llm,phr=tpl` | 8 | 240 | 0.28 | -0.34 | -0.07 |
| `sel=evoi,upd=rule,phr=tpl` | 3 | 240 | 0.09 | -0.44 | -0.10 |
| `sel=evoi,upd=rule,phr=tpl` | 5 | 240 | 0.23 | -0.38 | -0.10 |
| `sel=evoi,upd=rule,phr=tpl` | 8 | 240 | 0.22 | -0.39 | -0.10 |
| `sel=evoi,upd=llm,phr=tpl` | 3 | 240 | 0.12 | -0.42 | -0.08 |
| `sel=evoi,upd=llm,phr=tpl` | 5 | 240 | 0.22 | -0.35 | -0.08 |
| `sel=evoi,upd=llm,phr=tpl` | 8 | 240 | 0.27 | -0.25 | +0.04 |
| `sel=eig_mc,upd=llm,phr=tpl` | 5 | 240 | 0.24 | -0.36 | -0.10 |

## Per-turn curves

![curve_mass_on_truth_K3](../../docs/figures/m17_full/curve_mass_on_truth_K3.png)
![curve_mass_on_truth_K5](../../docs/figures/m17_full/curve_mass_on_truth_K5.png)
![curve_mass_on_truth_K8](../../docs/figures/m17_full/curve_mass_on_truth_K8.png)
![curve_map_accuracy_K3](../../docs/figures/m17_full/curve_map_accuracy_K3.png)
![curve_map_accuracy_K5](../../docs/figures/m17_full/curve_map_accuracy_K5.png)
![curve_map_accuracy_K8](../../docs/figures/m17_full/curve_map_accuracy_K8.png)
![curve_regret_K3](../../docs/figures/m17_full/curve_regret_K3.png)
![curve_regret_K5](../../docs/figures/m17_full/curve_regret_K5.png)
![curve_regret_K8](../../docs/figures/m17_full/curve_regret_K8.png)
