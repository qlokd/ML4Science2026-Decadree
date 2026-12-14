# Legacy pipeline (first regression model)

**Historical: not used in the report.** It is kept to show where the project started.

The first model of the project, `src/legacy/train.py`, is a regression on the 12 criteria with a frozen CamemBERT. It still works on the data of the first extraction, which is kept in `data/` next to the new pipeline. The new pipeline never overwrites these files:

| file | used by |
|---|---|
| `data/extracted/input_YYYY.json` | first extraction (texts + 12 criteria) |
| `data/cleaned/cleaned_YYYY.json`, `data/cleaned/merged.json` | `src/legacy/train.py` |
| `data/cleaned/<source>.json` | new pipeline (`prepare_data.py`, then `src/model/`) |

Needs the model dependencies (see `src/model/README.md`).

```bash
python src/legacy/train.py      # reads data/cleaned/merged.json, saves runs/camembert_regression.pt
```

`merged.json` and the `input_YYYY.json` files come with the data archive `decadree_pipeline.zip` (see "Data access" in the root README). To rebuild `merged.json` from the first extraction:

```bash
# 1. clean each year (same command for 2021 ... 2025)
python src/cleaning/preprocesser.py data/extracted/input_2020.json data/cleaned/cleaned_2020.json

# 2. merge (list the files explicitly: PowerShell does not expand *)
python src/legacy/merge_json.py data/cleaned/cleaned_2020.json data/cleaned/cleaned_2021.json data/cleaned/cleaned_2022.json data/cleaned/cleaned_2023.json data/cleaned/cleaned_2024.json data/cleaned/cleaned_2025.json -o data/cleaned/merged.json

# 3. drop the articles whose 12 criteria are not all valid (train.py stops on them)...
python src/legacy/remove_invalid.py          # writes data/cleaned/merged_clean.json
# Use the result as merged.json
mv data/cleaned/merged_clean.json data/cleaned/merged.json          # Windows: Move-Item -Force data/cleaned/merged_clean.json data/cleaned/merged.json
```

The regression uses its own random split (70/15/15), so its scores cannot be compared directly with the MIL table, which uses the temporal split of `prepare_data.py`.

`count_characters.py` prints the length of every article of a JSON file (`python src/legacy/count_characters.py data/cleaned/merged.json`).
