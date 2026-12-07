"""TASR's stopping rule replayed on the 5-round traces of run_tasr.py, with upstream's own functions (unedited):
per-round isotonic calibration of answer_token_margin -> P(EM) fitted on the calibration traces (enrich_lp.fit_margin_per_round,
predict_margin_per_round), answer stability and the headline rule AS_m25 (exp_headline_table.prep, AS_m25, per_q_stop:
stop at the first round whose normalised answer equals the previous round's and whose calibrated margin exceeds 0.25, else
round 5). Writes predictions.jsonl (id, pred, stop_round) and costs.jsonl (id, prompt tokens and calls up to the stop round).

    env/bin/python -I replay_tasr.py --calib <calib dir> --run <run dir>
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "upstream/src"))
import pandas as pd  # noqa: E402
from enrich_lp import fit_margin_per_round, predict_margin_per_round  # noqa: E402
from exp_headline_table import AS_m25, per_q_stop, prep  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", required=True)
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    calib, run = Path(a.calib), Path(a.run)
    models = fit_margin_per_round(pd.read_parquet(calib / "signal_log_lp.parquet"), label_col="current_em")
    df = pd.read_parquet(run / "signal_log_lp.parquet")
    df["calibrated_logit_margin"] = predict_margin_per_round(models, df)
    df.to_parquet(run / "signal_log_lp_enriched.parquet", index=False)
    df = prep(run / "signal_log_lp_enriched.parquet")
    tok = {}
    for x in open(run / "llm_calls.jsonl"):  # one call per round, logged in round order
        c = json.loads(x); tok.setdefault(c["qid"], []).append(c["prompt_tokens"] or 0)
    with open(run / "predictions.jsonl", "w") as fp, open(run / "costs.jsonl", "w") as fc:
        ans = {(r.qid, int(r.round)): r.current_answer for r in df.itertuples()}
        for r in per_q_stop(df, AS_m25).itertuples():  # upstream's stop: first round meeting the rule, else round 5
            k = int(r.calls)
            fp.write(json.dumps({"id": r.qid, "pred": ans[(r.qid, k)], "stop_round": k}) + "\n")
            fc.write(json.dumps({"id": r.qid, "prompt_tokens": sum(tok.get(r.qid, [])[:k]), "calls": k,
                                 "logged_calls": len(tok.get(r.qid, []))}) + "\n")
    stops = df.groupby("qid").size()
    print(f"{run}: {len(stops)} questions; calibration rounds {sorted(models)}")


if __name__ == "__main__":
    main()
