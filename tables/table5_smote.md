Table 5. Embedding-space SMOTE: logistic regression baseline versus SMOTE-balanced classifier. EO values carry subject-level bootstrap 95% confidence intervals. Baseline test FAR is 0.87% (SphereFace), 1.11% (VGG16), 2.27% (ResNet50), 2.35% (SENet50).

| Architecture | EO Diff (base.) | EO Diff (SMOTE) | FNMR (base.) | FNMR (SMOTE) | FMR (base.) | FMR (SMOTE) |
|:-|-:|-:|-:|-:|-:|-:|
| SphereFace | 0.1097 [0.0803, 0.2317] | 0.1103 [0.0802, 0.2305] | 2.00× | 1.98× | 12.09× | 12.16× |
| VGG16 | 0.1253 [0.0983, 0.2065] | 0.1185 [0.0932, 0.1947] | 1.18× | 1.16× | 4.88× | 5.02× |
| ResNet50 | 0.1500 [0.1098, 0.2402] | 0.1528 [0.1105, 0.2420] | 1.83× | 1.80× | 2.05× | 2.38× |
| SENet50 | 0.1500 [0.1078, 0.2570] | 0.1440 [0.1022, 0.2513] | 1.91× | 1.78× | 3.62× | 3.98× |
