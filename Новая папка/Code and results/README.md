# Uzbek appeal classification — revised experiments

1. `python groups.py data/appeals.csv data/appeals_with_templates.csv` — recover base templates
2. `python families.py data/appeals_with_templates.csv data/appeals_with_families.csv` — merge one-word paraphrases into families
3. `python run_classic.py data/appeals_with_families.csv out` — TF-IDF models, protocols A/B/C, ablation, statistics; writes `out/folds_family_disjoint.csv`
4. On Colab (T4 GPU): upload `transformer_experiments.py` and `folds_family_disjoint.csv`, run `!pip install -q transformers accelerate` then `!python transformer_experiments.py`; download `transformer_outputs.zip`
5. `python summarize_transformers.py transformer_outputs.zip out`
6. `python make_figures.py out fig && python make_framework.py && python build_article.py original.docx out fig revised.docx && python build_letter.py out letter.docx`
