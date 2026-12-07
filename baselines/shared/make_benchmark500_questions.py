"""Write shared/benchmark500/{musique,2wiki}.jsonl (id, question, answers) from IRCoT's processed benchmark500 files, with the same
ids and order (answers = the spans of answers_objects). Prints counts
and hashes only."""
import hashlib, json, pathlib
B = pathlib.Path(__file__).resolve().parent.parent
for ds, d in (('musique', 'musique'), ('2wiki', '2wikimultihopqa')):
    src = B / f'ircot/work/processed_data/{d}/benchmark500.jsonl'
    out = B / f'shared/benchmark500/{ds}.jsonl'
    rows = []
    for line in open(src, encoding='utf-8'):
        r = json.loads(line)
        spans = []
        for o in r['answers_objects']:
            for s in o['spans']:
                if s not in spans:
                    spans.append(s)
        rows.append({'id': r['question_id'], 'question': r['question_text'], 'answers': spans})
    out.write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in rows), encoding='utf-8')
    print(ds, len(rows), 'src', hashlib.sha256(src.read_bytes()).hexdigest()[:16], 'out', hashlib.sha256(out.read_bytes()).hexdigest()[:16])
