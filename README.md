# Psalm Reuse Detection in Distinctiones

This repository documents an experiment comparing three approaches to Psalm reuse detection in medieval collections of distinctiones:

- `passim`
- `TRACE`
- `VulgataSpaCy`

The project combines TEI-based data preparation, gold-standard annotation, method-specific input generation, and result evaluation across several levels of textual granularity.

## Repository structure

```text
.
├── README.md
├── data/
│   ├── annotations/              # gold-standard evaluation tables
│   ├── passim_inputs/            # JSONL inputs and chunked batches for passim
│   ├── raw/tei/                  # source TEI files
│   ├── reference_csv/            # Psalter tables by psalm / by verse
│   └── trace_corpora/            # plain-text corpora for TRACE
├── methods/
│   ├── passim/                   # passim launch scripts
│   ├── trace/                    # TRACE method notes
│   └── vulgataspacy/             # VulgataSpaCy scripts
├── scripts/                      # comparison and utility scripts
├── results/
│   ├── passim/                   # merged passim outputs
│   ├── trace/                    # preserved TRACE evaluation table
│   └── vulgataspacy/             # threshold runs and tuning plot
├── notebooks/                    # exploratory and pipeline notebooks
└── imgs/                         # exported figures
```

## Data preparation

All three methods were executed on a server rather than entirely inside this repository checkout. For that reason, some intermediate execution artifacts are intentionally absent here, including server-side run folders and VulgataSpaCy build products such as the Annoy index and intermediate Psalm vector files.

## Requirements

This repository is best understood as a documented experiment with preserved inputs, outputs, and evaluation artifacts, rather than as a one-command reproducible package.

To inspect and reuse the materials included here, you only need:

- Python 3
- Jupyter Notebook, if you want to open the notebooks in `notebooks/`
- the method-specific software itself if you want to rerun external tools such as `passim` or TRACE in your own environment

What can be reproduced directly from the current repository state:

- the evaluation gold standards in [data/annotations](data/annotations)
- the prepared `passim` JSONL inputs in [data/passim_inputs/jsonl](data/passim_inputs/jsonl)
- the prepared TRACE corpora in [data/trace_corpora](data/trace_corpora)
- the comparison tables and plots generated from the preserved outputs via [scripts/compare_methods.py](scripts/compare_methods.py)

What is not fully reproducible from this checkout alone:

- the original server-side execution environment used for the large-scale `passim`, TRACE, and VulgataSpaCy runs
- unpublished Roman Psalter-derived reference tables that were used during the experiment but are not redistributed here
- VulgataSpaCy intermediate build artifacts such as the Annoy index and Psalm vector files

### 1. Extract Psalm quotations from TEI

The notebook processes several TEI witnesses independently because the markup conventions differ from one collection to another:

- `Garnier de Saint-Victor`
- `Alain de Lille`
- `Ralph of Longchamp`
- `Nicolas de Gorran`
- `Ranulf Higden`

For each corpus, the extraction logic targets TEI structures such as `<p>`, `<hi>`, `<cit>`, `<bibl>`, and `<note>`, then recovers:

- `paragraph_id`
- biblical reference
- quoted text

The cleaning stage normalizes brackets, punctuation, ligatures such as `æ`, malformed reference forms, and very short or obviously noisy hits.

### 2. Harmonize references and merge collections

After collection-specific extraction, the notebook standardizes the schema into a shared table with:

- `source`
- `paragraph_id`
- `REF_book`
- `REF_verse`
- `Text`

These tables are merged into one combined dataset of biblical citations across five collections.

### 3. Restrict to Psalms and build the gold standard

The combined table is then filtered to retain only Psalm references with recoverable chapter and verse information. The workflow:

- keeps rows where `REF_book == "Ps"`
- removes uncertain references containing `?`
- splits `REF_verse` into `REF_chapter` and `REF_verse`
- maps `paragraph_id` prefixes to author names
- removes near-duplicate quotations

The resulting Psalm-level gold standard is stored in:

- [data/annotations/annotated_psalms_for_eval_5collections.csv](data/annotations/annotated_psalms_for_eval_5collections.csv)

### 4. Build paragraph-level evaluation data

The notebook then returns to the TEI files, indexes elements by `xml:id`, reconstructs the full paragraph text, and removes explicit Psalm references from the paragraph context. This produces a noisier evaluation dataset in which a quotation is embedded in surrounding prose.

Output:

- [data/annotations/annotated_paragraphs_for_eval_5collections.csv](data/annotations/annotated_paragraphs_for_eval_5collections.csv)

### 5. Prepare passim inputs

Using the annotated paragraph dataset and the Roman Psalter tables, the notebook generates JSONL inputs for several alignment settings:

- psalm reference vs Psalm quotation
- psalm reference vs paragraph
- verse reference vs Psalm quotation
- verse reference vs paragraph

These files are stored in:

- [data/passim_inputs/jsonl](data/passim_inputs/jsonl)

They are then split into bounded-size batches for large-scale execution with `passim`:

- [data/passim_inputs/splitted_250](data/passim_inputs/splitted_250)

### 6. Prepare TRACE corpora

The same notebook also exports plain-text corpora for TRACE:

- Psalm references by psalm
- Psalm references by verse
- source quotations
- source paragraphs

These corpora are stored in:

- [data/trace_corpora](data/trace_corpora)

## Methods and outputs

### passim

Inputs:

- JSONL files in [data/passim_inputs/jsonl](data/passim_inputs/jsonl)
- chunked batches in [data/passim_inputs/splitted_250](data/passim_inputs/splitted_250)

Script:

- [methods/passim/passim_run_all_jsons_march.sh](methods/passim/passim_run_all_jsons_march.sh)

Merged outputs:

- [results/passim](results/passim)

### TRACE

Prepared corpora:

- [data/trace_corpora](data/trace_corpora)

Current preserved outputs:

- [results/trace/trace_results_all_march.csv](results/trace/trace_results_all_march.csv)

### VulgataSpaCy

Scripts:

- [methods/vulgataspacy/vulgata_psalms.py](methods/vulgataspacy/vulgata_psalms.py)
- [methods/vulgataspacy/psalms_tuning.py](methods/vulgataspacy/psalms_tuning.py)

Outputs:

- [results/vulgataspacy](results/vulgataspacy)

## Reference data

The experiment relied on Roman Psalter reference tables derived from a text kindly shared with us by Martin Morard.

Because that edition has not yet been published, the derived CSV reference tables are not redistributed in this repository. The [data/reference_csv](data/reference_csv) directory is therefore present only as a placeholder for the reference material used during the original runs.

A very similar experiment can nevertheless be reproduced with openly available material, for example by relying on the Clementine Vulgate or on the Roman Psalter available here:

- <https://github.com/Svetlana-Yatsyk/roman_psalter/>

## Comparison script

The repository includes a comparison script:

- [scripts/compare_methods.py](scripts/compare_methods.py)

It produces comparison CSV files in [results/comparison](results/comparison):

- `method_comparison_all_configs.csv`
- `method_comparison_best_configs.csv`
- `passim_metrics.csv`
- `trace_metrics.csv`
- `vulgataspacy_metrics.csv`

It also writes method-specific SVG plots to [results/comparison/plots](results/comparison/plots):

- `*_metrics_by_params.svg`: precision, recall, and F1 across parameter configurations, shown as percentages
- `*_tp_fp_fn_percent.svg`: TP, FP, and FN shares for each configuration, shown as percentages
- `top5_f1_overall.svg`: top five configurations by F1 across all methods

The script works with the repository in its current state:

- it reconstructs `passim` predictions from merged cluster JSON files
- it reads TRACE from the preserved exported evaluation table
- it computes VulgataSpaCy metrics from the saved threshold result CSV files

TRACE is therefore compared from the single preserved exported table, while `passim` and VulgataSpaCy are recalculated from the available output artifacts.

For `passim`, the comparison table includes two matching scopes:

- `strict_source`: prediction must match the exact annotated source row
- `paragraph_aware`: prediction is counted as correct if the predicted Psalm or verse is attested anywhere in the same `paragraph_id`

The second scope is included because passim can align a reuse hit to a neighboring citation unit inside the same paragraph, which is especially visible in some Nicolas de Gorran cases.

The `passim` CSV now also separates the parsed parameter combination into dedicated columns:

- `passim_n`
- `passim_a`
- `passim_m`
- `passim_df`
- `passim_g`
- `parameter_combo`
