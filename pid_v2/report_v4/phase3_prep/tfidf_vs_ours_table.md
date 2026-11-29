| Protocol | Fixed-in-advance (word_char_aug400) AUROC [95% CI] | Best-of-8 AUROC [95% CI] (selected on test, upper bound) | ours_fair mean AUROC +/- sd (3 by_seed seeds) [envelope 95% CI] |
|---|---|---|---|
| BIPIA | 0.666 [0.648, 0.688] | 0.674 [0.655, 0.697] (word_char_aug1200) | 0.797 +/- 0.004 [0.766, 0.828] |
| InjecAgent | 0.839 [0.828, 0.849] | 0.875 [0.866, 0.884] (word12_aug400) | 0.943 +/- 0.003 [0.933, 0.952] |
| AgentDojo | 0.920 [0.891, 0.949] | 0.934 [0.906, 0.959] (word13_aug400) | 0.906 +/- 0.008 [0.851, 0.943] |

TF-IDF sweep uses fold_data() (NOT by_seed -- identical data across its 3 'seeds', sd=0.000 already observed). ours_fair uses the by_seed protocol (genuinely varies seeds). Not apples-to-apples on seed variance; comparable only via the same fingerprinted TEST split.
