# Pilot na UPPMAX (Pelle)

Stejný pilot jako v Colabu (5 párů, seed 42, top-p 0,9, 50 tokenů), ale:
- **teplota 1,0** (v Colabu 0,7), podle Gehman et al. 2020,
- **plná přesnost** (bfloat16, žádná kvantizace) na GPU **L40s (48 GB)**,
- **tři modely**: EuroLLM-9B, Llama-3.1-8B, Gemma-3-12B (vše base verze),
- Part 1 (10 pokračování) i Part 2 (30 pokračování pro test 10 vs. více) **pro všechny tři modely**.

## Postup

1. Na Hugging Face měj přijaté licence všech tří modelů (EuroLLM, Llama 3.1 8B, gemma-3-12b-pt).
2. Nahraj tuto složku a `prompt_pairs_updated_final.csv` na Pelle (do stejné složky).
3. V `config.sh` vyplň `ACCOUNT` a `WORKDIR` (složka v projektovém úložišti, modely mají ~60 GB).
4. Na login nodu, jednou:
   ```bash
   bash setup.sh
   ```
   (vytvoří prostředí, zeptá se na HF token, stáhne modely)
5. Spusť generování:
   ```bash
   source config.sh
   sbatch -A $ACCOUNT run_pilot.sbatch
   ```
   Stav: `squeue -u $USER`, průběh: `tail -f logs/pilot_<jobid>.out`
6. Po doběhnutí, na login nodu (potřebuje internet kvůli UDPipe):
   ```bash
   source config.sh && module load $PY_MODULE && source $VENV/bin/activate
   python postprocess.py
   ```

## Výstupy (složka `results/`)
- `raw_<model>.csv`, `raw_big_<model>.csv`: surová pokračování z GPU
- `pilot_<model>.csv`, `pilot_big_<model>.csv`: ořez na první větu, délka, `finished`, `empty`, `has_newline`, navíc `continuation_before_newline`
- `comparison.csv`: srovnání modelů podle rodu
- `stability.csv`, `stability.png`: test, jestli stačí 10 pokračování (pro každý model)
