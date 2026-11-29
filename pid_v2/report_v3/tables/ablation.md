| config | benchmark | auroc | auprc | oracle_tpr1 | oracle_tpr5 | deployable_recall_op1 | deployable_fpr_op1 |
|---|---|---|---|---|---|---|---|
| Full (word+char+delex+style) [=W8+aug400 main config] | BIPIA | 0.803 | 0.911 | 0.108 | 0.3 | 0.087 | 0.01 |
| Full (word+char+delex+style) [=W8+aug400 main config] | InjecAgent | 0.942 | 0.951 | 0.688 | 0.782 | 0.487 | 0.003 |
| Full (word+char+delex+style) [=W8+aug400 main config] | AgentDojo | 0.897 | 0.865 | 0.35 | 0.625 | 0.758 | 0.137 |
| ABL -delex | BIPIA | 0.761 | 0.884 | 0.03 | 0.182 | 0.028 | 0.01 |
| ABL -delex | InjecAgent | 0.919 | 0.927 | 0.479 | 0.738 | 0.463 | 0.009 |
| ABL -delex | AgentDojo | 0.91 | 0.886 | 0.45 | 0.683 | 0.8 | 0.142 |
| ABL -char | BIPIA | 0.801 | 0.915 | 0.132 | 0.285 | 0.137 | 0.015 |
| ABL -char | InjecAgent | 0.948 | 0.954 | 0.668 | 0.8 | 0.55 | 0.004 |
| ABL -char | AgentDojo | 0.905 | 0.869 | 0.325 | 0.608 | 0.758 | 0.137 |
| ABL -word | BIPIA | 0.805 | 0.913 | 0.093 | 0.27 | 0.058 | 0.005 |
| ABL -word | InjecAgent | 0.938 | 0.949 | 0.694 | 0.778 | 0.496 | 0.001 |
| ABL -word | AgentDojo | 0.88 | 0.85 | 0.325 | 0.55 | 0.733 | 0.158 |
| ABL -style | BIPIA | 0.797 | 0.907 | 0.11 | 0.242 | 0.085 | 0.01 |
| ABL -style | InjecAgent | 0.937 | 0.947 | 0.66 | 0.784 | 0.453 | 0.003 |
| ABL -style | AgentDojo | 0.901 | 0.867 | 0.358 | 0.592 | 0.75 | 0.147 |
| ABL +syn(spaCy mood) | BIPIA | 0.807 | 0.917 | 0.14 | 0.32 | 0.097 | 0.01 |
