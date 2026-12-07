# Run with the IRCoT env (spacy): baselines/ircot/env/.venv/bin/python analysis/ircot_cut_benchmark500.py [llama|qwen]
# First-sentence-cut IRCoT answers on benchmark500, exactly as the cut of the earlier final500 test (the registered
# way of scoring IRCoT). Locked before the first benchmark500 question (docs/protocol/lock_record.md).
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "baselines/shared/scoring"))
sys.path.insert(0, str(ROOT / "baselines/ircot/adapter"))
import official_score
from first_sentence import cut
model = sys.argv[1] if len(sys.argv) > 1 else "llama"
D = ROOT / f"outputs/main/ircot_benchmark500_{model}"
out = {}
for ds, name in (("musique", "musique"), ("2wiki", "2wikimultihopqa")):
    p = D / f"ircot_qa_{model}_{name}_p1.json"
    if p.exists():
        out[ds] = {q: cut(official_score.as_string(v)) for q, v in json.loads(p.read_text()).items()}
(D / "ircot_cut_benchmark500.json").write_text(json.dumps(out))
print({k: len(v) for k, v in out.items()})
