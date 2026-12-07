#!/usr/bin/env bash
# The baseline runs of the paper, with the commands of the run scripts used on the L4 machine (paths made relative to this
# repository; logging and resume checks left out). One request at a time against one Ollama server (README.md, section 2).
# Each method's environment and setup are in its README; IRCoT's BM25 index and retriever server serve every method here.
#
#   bash baselines/run_baselines.sh inputs                                   question files for IRCoT and for the other methods
#   bash baselines/run_baselines.sh ircot <llama|qwen|qwen14> <musique|2wiki>
#   bash baselines/run_baselines.sh <iterretgen|flare|tasr> <llama|qwen> <musique|2wiki>
#   bash baselines/run_baselines.sh searchr1 <musique|2wiki> <checkpoint folder>
#   bash baselines/run_baselines.sh extract <iterretgen|flare> <llama|qwen> <musique|2wiki>
#
# Outputs follow the layout of outputs/ (README.md): runs/main/ircot_benchmark500_<llm>/ for IRCoT with Llama and Qwen-7B,
# runs/postlock/ircot_benchmark500_qwen14/ for IRCoT with Qwen-14B, runs/postlock/<method>_<llm>/<dataset>/ for the others.
set -euo pipefail
cd "$(dirname "$0")/.."
R=$PWD; B=$R/baselines; Q=$B/shared/benchmark500
llm_of() { case $1 in llama) echo llama3.1:8b-instruct-q8_0;; qwen) echo qwen2.5:7b-instruct-q8_0;; qwen14) echo qwen2.5:14b-instruct-q8_0;; esac; }

inputs() {
  PYTHONPATH=src python baselines/ircot/adapter/make_benchmark500.py          # -> baselines/ircot/work/processed_data/<name>/benchmark500.jsonl
  PYTHONPATH=src python baselines/shared/make_benchmark500_questions.py      # -> baselines/shared/benchmark500/<dataset>.jsonl
}

ircot() {   # llama|qwen|qwen14 dataset; IRCoT's chosen configuration (configs/chosen/), prompt set 1
  local model=$1 ds=$2 name k d served omodel digest folder
  [ $ds = 2wiki ] && { name=2wikimultihopqa; k=8; d=2; } || { name=musique; k=4; d=2; }
  case $model in
    llama)  served=Meta-Llama-3.1-8B-Instruct; omodel=llama3.1:8b-instruct-q8_0; digest=b158ded76fa05be6bce8a682099ce5df8c5571340a04cf63a2923464679db576; folder=$R/runs/main/ircot_benchmark500_llama;;
    qwen)   served=Qwen2.5-7B-Instruct; omodel=qwen2.5:7b-instruct-q8_0; digest=2d9500c948416525a044cc51a47a1ef93deb045aebf2f61e8d6b3ac3a3cf2290; folder=$R/runs/main/ircot_benchmark500_qwen;;
    qwen14) served=Qwen2.5-14B-Instruct; omodel=qwen2.5:14b-instruct-q8_0; digest=985c5f25dfe9efc35ddc56609db52f45e66482d3c43da39ee89ab2a9b8c8ffbf; folder=$R/runs/postlock/ircot_benchmark500_qwen14;;
  esac
  # Qwen-14B uses the Qwen-7B configuration file unchanged (same tokenizer for prompt fitting), under its own name.
  local cfgname=ircot_qa_${model}_${name}____prompt_set_1___bm25_retrieval_count__${k}___distractor_count__${d}.jsonnet
  local W=$B/ircot/work; mkdir -p $folder $W/instantiated_configs
  cp $B/ircot/configs/chosen/${cfgname/qwen14/qwen} $W/instantiated_configs/$cfgname
  rm -rf ~/.cache/llmcalls
  (cd $W && nohup ../env/.venv/bin/uvicorn serve:app --port 8000 --app-dir retriever_server >> $folder/retriever.log 2>&1 &)
  (cd $B/ircot/adapter && OLLAMA_HOST=http://127.0.0.1:11434 IRCOT_OLLAMA_MODEL=$omodel IRCOT_OLLAMA_DIGEST=$digest IRCOT_SERVED_NAME=$served \
     nohup python3 llm_server.py --port 8010 --log $folder/llm_calls_ircot_${model}_${ds}.jsonl >> $folder/llm_server.log 2>&1 &)
  sleep 15
  (cd $W && RETRIEVER_HOST=http://localhost RETRIEVER_PORT=8000 LLM_SERVER_HOST=http://localhost LLM_SERVER_PORT=8010 \
     NLTK_DATA=$B/ircot/env/.venv/nltk_data ../env/.venv/bin/python -W ignore -m commaqa.inference.configurable_inference \
     --config instantiated_configs/$cfgname --input processed_data/$name/benchmark500.jsonl \
     --output $folder/ircot_qa_${model}_${name}_p1.json --silent >> $folder/inference.log 2>&1) || true
  pkill -f "uvicorn serve:app --port 8000" || true; pkill -f "llm_server.py --port 8010" || true
  # Then the first-sentence cut (fixed before the test), with IRCoT's environment (spaCy):
  #   baselines/ircot/env/.venv/bin/python analysis/ircot_cut_benchmark500.py <llama|qwen>   (reads outputs/main; Qwen-14B: analysis/score_ircot_qwen14.py --cut)
}

iterretgen() {   # llm dataset
  export BASELINE_LLM=$(llm_of $1); local d=$R/runs/postlock/iterretgen_$1/$2; mkdir -p $d
  (cd $B/iterretgen && env/bin/python -I run_iterretgen.py --dataset $2 --questions $Q/$2.jsonl --out $d) >> $d/run.log 2>&1
}

flare() {   # llm dataset; FLARE runs in chunks of 25 questions, one process per chunk, behind its completions server
  export BASELINE_LLM=$(llm_of $1); local d=$R/runs/postlock/flare_$1/$2; mkdir -p $d/chunks
  [ -f $d/chunks/q_00.jsonl ] || split -l 25 -d -a 2 --additional-suffix=.jsonl $Q/$2.jsonl $d/chunks/q_
  (cd $B/flare && nohup env/bin/python -I adapter/completions_server.py --port 8020 --log $d/llm_calls.jsonl >> $d/server.log 2>&1 &); sleep 5
  for c in $d/chunks/q_*.jsonl; do k=$(basename $c .jsonl); k=${k#q_}
    (cd $B/flare && env/bin/python -I adapter/run_flare.py --dataset $2 --questions $c --out $d/chunk_$k.jsonl) >> $d/run.log 2>&1
  done
  pkill -f "completions_server.py --port 8020" || true
}

tasr() {   # llm dataset: calibration traces (100 tuning questions), test traces, replay of the AS_m25 stopping rule
  export BASELINE_LLM=$(llm_of $1); local c=$R/runs/postlock/tasr_$1/calib_$2 d=$R/runs/postlock/tasr_$1/$2; mkdir -p $c $d
  (cd $B/tasr && env/bin/python -I run_tasr.py --dataset $2 --questions $B/shared/tasr_calib/$2.jsonl --out $c) >> $c/run.log 2>&1
  (cd $B/tasr && env/bin/python -I run_tasr.py --dataset $2 --questions $Q/$2.jsonl --out $d) >> $d/run.log 2>&1
  (cd $B/tasr && env/bin/python -I replay_tasr.py --calib $c --run $d) >> $d/replay.log 2>&1
}

searchr1() {   # dataset checkpoint; Qwen only (the published checkpoint), on the GPU without Ollama models loaded
  local d=$R/runs/postlock/searchr1_qwen/$1; mkdir -p $d
  (cd $B/searchr1 && env/bin/python -I run_searchr1.py --dataset $1 --questions $Q/$1.jsonl --out $d --model $2) >> $d/run.log 2>&1
}

extract() {   # method llm dataset: the answer extraction of the evaluation plan (amendment 4) on a finished run
  local d=$R/runs/postlock/$1_$2/$3 pred
  [ $1 = flare ] && pred=$d || pred=$d/predictions.jsonl
  (cd $B/shared && python3 -I extract_answers.py --model $(llm_of $2) --questions benchmark500/$3.jsonl --pred $pred --out $d/extracted) > $d/extract.log 2>&1
}

cmd=$1; shift; $cmd "$@"
