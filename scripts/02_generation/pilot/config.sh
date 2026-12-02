# ---- Fill in these two lines ----
export ACCOUNT="uppmax20XX-X-XXX"          # your compute project (Pelle: uppmax[year]-[code]-[index])
export WORKDIR="/proj/CHANGE_ME/rnd_pilot"   # a folder in your project storage (models need ~60 GB, home is too small)

# ---- Do not change ----
export PY_MODULE="Python/3.12.3-GCCcore-13.3.0"
export VENV="$WORKDIR/venv"
export HF_HOME="$WORKDIR/hf_cache"           # downloaded models go here
export MODELS="utter-project/EuroLLM-9B meta-llama/Llama-3.1-8B google/gemma-3-12b-pt"
