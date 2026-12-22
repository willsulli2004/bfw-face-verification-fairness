Table 2. Cross-architecture fairness metrics under each architecture's own 1%-FAR-calibrated global threshold, with subject-level bootstrap 95% confidence intervals (the DP intervals are in baseline_metrics_ci.csv and dp_intervals.csv).

| Architecture | Threshold | Overall FAR | Overall FRR | DP Diff | EO Diff [95% CI] | FNMR Ratio [95% CI] | FMR Ratio [95% CI] |
|:-|-:|-:|-:|-:|-:|-:|-:|
| SphereFace | 0.3055 | 0.0081 | 0.1474 | 0.0210 | 0.1210 [0.0845, 0.2387] | 2.21× [1.84×, 4.49×] | 16.14× [6.89×, 184.20×] |
| VGG16 | 0.7635 | 0.0056 | 0.7215 | 0.0514 | 0.2132 [0.1428, 0.2945] | 1.36× [1.22×, 1.56×] | 39.58× [18.55×, 601.23×] |
| ResNet50 | 0.5348 | 0.0087 | 0.2414 | 0.0240 | 0.1508 [0.1067, 0.2585] | 1.80× [1.54×, 2.95×] | 19.36× [8.79×, unbounded] |
| SENet50 | 0.6100 | 0.0088 | 0.2307 | 0.0311 | 0.1577 [0.1140, 0.2705] | 1.94× [1.63×, 3.30×] | 19.77× [10.27×, 230.98×] |
