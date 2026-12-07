# Scoring

`official_score.py` and `compare_ircot.py` score answer predictions with the official evaluation scripts of each dataset, as
IRCoT's `evaluate.py --official` does (`official_evaluate_by_dicts`, upstream commit 3c1820f): gold records from the raw dev file,
gold aliases (MuSiQue `answer_aliases`; 2WikiMultihopQA `id_aliases.json` and nationality names), numbers rounded to three
decimals. The analysis scripts (`analysis/`) import these functions for every system.

Official scripts in `../official_evaluation/`, at the commits of IRCoT's `download/official_eval.sh`: 2wikimultihopqa 6bdd033
(`2wikimultihop_evaluate_v1.1.py`), musique 24cc5b2 (`evaluate_v1.0.py`); each keeps its license.

Check: rescoring IRCoT's released test predictions (24 MuSiQue and 2WikiMultihopQA prediction files of upstream's
`download/predictions.sh`) with `official_score.py` gives the EM and F1 of IRCoT's own metric files in 24 of 24.
