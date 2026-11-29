# Exploratory MRQA OOD pilot

Two official OOD development datasets, 200 distinct passages each. Results are exploratory and not pooled.

```
dataset   method           condition   n   em    f1
   DROP Baseline extra_1024_seed_101 200  7.0 16.30
   DROP Baseline extra_1024_seed_202 200  8.0 18.80
   DROP Baseline            original 200 10.0 24.81
   DROP     LoRA extra_1024_seed_101 200 29.0 37.90
   DROP     LoRA extra_1024_seed_202 200 26.5 33.81
   DROP     LoRA            original 200 38.0 48.02
  DuoRC Baseline extra_1024_seed_101 200  0.5 16.66
  DuoRC Baseline extra_1024_seed_202 200  1.0 14.94
  DuoRC Baseline            original 200  7.0 21.70
  DuoRC     LoRA extra_1024_seed_101 200 41.0 48.72
  DuoRC     LoRA extra_1024_seed_202 200 40.0 47.90
  DuoRC     LoRA            original 200 47.5 57.26
```

```
dataset metric            contrast  change_pp  ci95_low_pp  ci95_high_pp  passages  bootstrap_draws
  DuoRC     em            Baseline      -6.25       -10.00         -3.00       200             2000
  DuoRC     em                LoRA      -7.00       -11.75         -2.25       200             2000
  DuoRC     em LoRA_minus_Baseline      -0.75        -6.75          5.25       200             2000
  DuoRC     f1            Baseline      -5.90        -9.47         -2.48       200             2000
  DuoRC     f1                LoRA      -8.95       -13.64         -4.50       200             2000
  DuoRC     f1 LoRA_minus_Baseline      -3.05        -8.88          2.33       200             2000
   DROP     em            Baseline      -2.50        -6.25          1.00       200             2000
   DROP     em                LoRA     -10.25       -16.25         -4.25       200             2000
   DROP     em LoRA_minus_Baseline      -7.75       -14.25         -1.25       200             2000
   DROP     f1            Baseline      -7.26       -11.02         -3.56       200             2000
   DROP     f1                LoRA     -12.16       -18.16         -6.15       200             2000
   DROP     f1 LoRA_minus_Baseline      -4.90       -11.24          1.62       200             2000
```
