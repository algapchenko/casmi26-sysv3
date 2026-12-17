# Fixed-list comparisons

See the [experiment](experiment.md) for definitions. Each row is a paired change in MRR@25. Wins and losses count changes in first place only.

## Main set · 936 queries

| Pair | Score | Start → end | Before | After | Change | Paired 95% interval | Wins | Losses |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PhysKAN | Adjusted | 160 → 320 | 0.41310 | 0.42594 | +0.01284 | [+0.00199, +0.02455] | 33 | 26 |
| PhysKAN | Adjusted | 160 → trim | 0.41310 | 0.41043 | -0.00267 | [-0.00963, +0.00446] | 15 | 20 |
| PhysKAN | Adjusted | trim → 320 | 0.41043 | 0.42594 | +0.01551 | [+0.00549, +0.02609] | 31 | 19 |
| Standard | Adjusted | 160 → 320 | 0.41251 | 0.43290 | +0.02040 | [+0.00874, +0.03338] | 45 | 25 |
| Standard | Adjusted | 160 → trim | 0.41251 | 0.41708 | +0.00457 | [-0.00263, +0.01207] | 20 | 12 |
| Standard | Adjusted | trim → 320 | 0.41708 | 0.43290 | +0.01583 | [+0.00500, +0.02807] | 37 | 25 |
| PhysKAN | Plain | 160 → 320 | 0.39857 | 0.41227 | +0.01371 | [+0.00379, +0.02399] | 33 | 20 |
| PhysKAN | Plain | 160 → trim | 0.39857 | 0.40310 | +0.00454 | [-0.00189, +0.01131] | 23 | 13 |
| PhysKAN | Plain | trim → 320 | 0.40310 | 0.41227 | +0.00917 | [-0.00057, +0.01955] | 29 | 26 |
| Standard | Plain | 160 → 320 | 0.40630 | 0.42117 | +0.01487 | [+0.00384, +0.02689] | 32 | 23 |
| Standard | Plain | 160 → trim | 0.40630 | 0.41000 | +0.00370 | [-0.00334, +0.01089] | 16 | 13 |
| Standard | Plain | trim → 320 | 0.41000 | 0.42117 | +0.01117 | [+0.00045, +0.02289] | 30 | 24 |

## Second set · 300 queries

| Pair | Score | Start → end | Before | After | Change | Paired 95% interval | Wins | Losses |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PhysKAN | Adjusted | 160 → 320 | 0.86514 | 0.87189 | +0.00675 | [-0.00318, +0.01760] | 6 | 2 |
| PhysKAN | Adjusted | 160 → trim | 0.86514 | 0.86567 | +0.00053 | [-0.00829, +0.01022] | 3 | 3 |
| PhysKAN | Adjusted | trim → 320 | 0.86567 | 0.87189 | +0.00622 | [+0.00061, +0.01334] | 4 | 0 |
| Standard | Adjusted | 160 → 320 | 0.86452 | 0.85965 | -0.00486 | [-0.01347, +0.00329] | 2 | 4 |
| Standard | Adjusted | 160 → trim | 0.86452 | 0.85919 | -0.00532 | [-0.01182, -0.00032] | 0 | 3 |
| Standard | Adjusted | trim → 320 | 0.85919 | 0.85965 | +0.00046 | [-0.00698, +0.00823] | 3 | 2 |
| PhysKAN | Plain | 160 → 320 | 0.86325 | 0.86326 | +0.00000 | [-0.01022, +0.01009] | 5 | 4 |
| PhysKAN | Plain | 160 → trim | 0.86325 | 0.86272 | -0.00053 | [-0.00737, +0.00618] | 2 | 2 |
| PhysKAN | Plain | trim → 320 | 0.86272 | 0.86326 | +0.00053 | [-0.01049, +0.01145] | 6 | 5 |
| Standard | Plain | 160 → 320 | 0.86037 | 0.85723 | -0.00314 | [-0.01310, +0.00641] | 3 | 4 |
| Standard | Plain | 160 → trim | 0.86037 | 0.85640 | -0.00397 | [-0.00952, -0.00008] | 0 | 2 |
| Standard | Plain | trim → 320 | 0.85640 | 0.85723 | +0.00083 | [-0.00693, +0.00907] | 3 | 2 |
