| Model | Parameters | Best epoch / run | Train acc | Val acc | Train-Val gap | Test acc | Test macro F1 | F1 happy / neutral / sad | Minutes (CPU) |
|---|---|---|---|---|---|---|---|---|---|
| A_baseline | 683,011 | 15/23 | 0.901 | 0.705 | +0.196 | 0.711 | 0.694 | 0.83 / 0.61 / 0.64 | 5.1 |
| B_regularized | 684,067 | 23/31 | 0.682 | 0.722 | -0.040 | 0.716 | 0.690 | 0.86 / 0.65 / 0.56 | 18.7 |
| C_final | 1,766,179 | 18/26 | 0.766 | 0.765 | +0.000 | 0.763 | 0.747 | 0.89 / 0.67 / 0.68 | 36.0 |
