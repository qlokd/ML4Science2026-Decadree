# Known data problems (DécadréE spreadsheets)

## From the first extraction

### Spreadsheet structure (veille_violence_2023)

- The first sheet `données_récoltées_` holds the raw data: 435 articles. The header row is NOT the first row, so it has to be found by searching for the link column (`lien` or `article_title`).
- The 12 criteria are scored -1/0/1 in 3 blocks:
  - form: vocabulaire, sources, validité, hiérarchisation;
  - protagonists: victime, agresseur, relation, mécanismes;
  - context: statistiques, autres violences, citations, ressources.
- The header spelling doesn't match the official criterion names (trailing spaces, `sous-tendentles` with no space, curly apostrophes). Headers must be matched after normalising them, never by exact string.
- `table_de_codage_` is the codebook. It gives:
  - the numeric codes for media, rubric and violence type;
  - the meaning of each score;
  - the category thresholds: cat 1 ≥ 0.5, cat 2 from 0.5 to 0.09, cat 3 from 0 to -0.49, cat 4 ≤ -0.5.
- The other sheets are aggregates built with formulas.

### Problems

- Row 418 (2023): all 12 criteria are empty. It is probably the shifted row with "État de Vaud (vd.ch)" in the week column.
- Row 199 (2023): "La mention d'autres violences" is empty.
- Several aggregate blocks are empty templates (by size, agency, direct link, origin, author sex).
- Blick's category percentages add up to 123.7%. The `%` column in `les_types_de_violences` divides by about 1120 instead of 435.
- The per-media averages in `ventilation_selon_média_` look broken: ats, Blick and watson are close to 0 even though most of their articles are cat 2. Recompute them from the raw data instead of trusting them.
- 6 PDF names in 2023 have no file in the folder: rows 321 (`Swissdox_document`), 327, 328, 430, 431 and 443.
- Row 127's link (2023) is a webmail URL (`mail.infomaniak.com/...`), not an article, so its fetched text is junk.
- PDFs from Keystone-ATS are forwarded emails, so their text starts with email header lines (`de :`, `a :`, `date :`, `sujet :`). `src/cleaning/preprocesser.py` removes them.
- The weekly events sheet contains leftovers from an older edition (2019).
- Sites: swissdox needs a login, and Blick answers HTTP 403. Paywalled sites (Le Temps, 24heures, TdG, La Liberté, Arcinfo, Le Nouvelliste) only give the free part of the article.
- 2025 has no text and no URL, only titles. The texts were found by a web search on the title. A spot-check of 8 found about 3 doubtful matches (e.g. a 2026 article for a 2025 title), so check `found_url` before trusting a 2025 text.

## Found when rewriting the extraction

- **Two gold spreadsheets had not been extracted:**
  - `veille 2018 à 2020/2_veille février 2019 à février 2020` (1 120 labelled rows);
  - `veille 2024/archives/veille_violence_2024.xlsx` (295 rows). Only the 27-row tool output `02.12.2024_output_veillecorrigé…` had been used.
- **2019-20:**
  - 401 rows have `idem` in the link column: same article as the row above, published by another outlet.
  - The files are in weekly sub-folders and match the `identifiant` column (not `lien`), once accents are removed.
  - Some PDFs are web pages printed from a browser. They start with the cookie banner and the site menu.
- **2024 (archive sheet):**
  - From row 173 on, the article is pasted in the `titre` / `chapeau` / `texte` columns and there is no link.
  - Line breaks were lost when pasting, which glues words together ("enSuisse", "1erjuillet").
  - One mis-encoded "œ" ("c½ur").
  - Row 161: "Les statistiques" = -2.
- **2018-19:** this sheet does not use the 12 criteria (no labels).
- **2026 GEM CSVs:**
  - They are standard CSV files with line breaks inside quoted fields. `csv.Sniffer` guesses a wrong format on them and shifts the columns.
  - They contain the tool's labels and its "Explication - ..." columns (GPT rationale).
- **Hyperlinks:** about 65 link cells show a text (e.g. a file name) that differs from the hyperlink behind the cell. Both are kept (`link`, `link_target`).
- **File names:** folders copied from macOS use decomposed accents (NFD), so paths must be compared after Unicode normalisation.
- **Tool output:** in `Tableau de comparaison des méthodologies avec et sans outil.xlsx`, the 2025 labels mix the HES-SO dictionaries (vocabulaire, validité, auteur), GPT (sources, hiérarchisation, victime) and manual corrections ("si -1 il faut l'ajouter à la main"). They are silver labels.

## Found when analysing the first MIL results (2026-11-28)

- **"Ressources proposées" is coded more broadly than the codebook.**
  - 157 gold web articles have `ressources = 1` but no phone number, website, LAVI or help centre in their text. Examples: an article describing the "Demandez Angela" scheme, a hospital centre for victims, new shelters, or a hyperlink "plus d'infos sur ce site" whose URL is not part of the text.
  - The codebook says 1 = "numéro d'aide / site internet". Either the codebook or the coding should be clarified, and the coder should note *which* passage justifies the label.
  - The help box of 20 minutes ("Vous avez été témoin, victime ou auteur·e de violence? - Centres d'aide aux victimes LAVI") is sometimes dropped by the text extractor (trafilatura). This happened in 14 of the 1 684 cached pages: rare.
- **Page furniture in the texts.** About 520 articles end with "Vous avez trouvé une erreur? Merci de nous la signaler.", and about 280 contain "Une histoire à nous raconter?". Others contain cookie placeholders, the RTS menu or "Avez-vous apprécié cet article?". These are now removed (`text_utils.BOILERPLATE_PATTERNS`). Help boxes are kept, because they are resources.
- **Title and lead glued to the first paragraph.** `preprocesser.py` joins single line breaks, which is right for PDF text but merges the title, the lead and the first paragraph of web pages. The median first "sentence" was 27 words, and 13 once line breaks are kept (`clean_all.py`). This matters for "Hiérarchisation", which is about the title and the lead.
- **Rubric glued to the title** on lematin.ch and others ("FootballLe Graët? ..."): 71 articles. This comes from the page markup and is left as is.
- **Test years:** 2023-24 contain no "validité = -1" and only 11 "validité = 0", and "hiérarchisation = 0" appears 9 times. These classes cannot be evaluated on the test set.

## Found with the second round of results (2026-11-28)

- **Rubric glued to the title:** 413 web articles (20min.ch 220, lematin.ch 193), not 71 as first counted. It is now cut off with the page title kept by the extractor (`clean_all.py`).
- **"Hiérarchisation" -1 is mostly a shocking quote in the title**, often words of the aggressor: «J'ai tué ma femme, mais elle n'est pas encore morte», «C'est ma famille et j'en fais ce que je veux». A quote of the victims is coded +1: «Quand papa disait qu'il nous tuerait tous, on le croyait». With about 150 training examples, neither TF-IDF on the title alone (2 of 29 test cases found) nor the MIL learns it.
  - Suggestion for DécadréE: code the title separately ("problème dans le titre : oui/non" + type: citation de l'agresseur, sensationnalisme, euphémisme...). This is fast to code, one line per article, and gives a simple task to learn.
- **The GPT tool labels (silver, 2025) do not follow the human distribution:**

  | criterion | humans (2019-24) | GPT tool (2025) |
  |---|---|---|
  | validité = 1 | 88 % | 100 % (never 0 or -1) |
  | vocabulaire = 0 | 14 % | 43 % |
  | mécanismes = -1 | 6 % | 0 % |
  | autres violences = -1 | 41 % | 25 % |

  Part of this may be a real change of the 2025 articles. No article was coded both by the tool and by hand (1 pair in the whole dataset), so the agreement between tool and humans cannot be measured.
  - Suggestion: code by hand about 50 articles already labelled by the tool.
- **Adding the silver labels brings no measurable gain** (MIL: 0.501 ± 0.006 with silver vs 0.507 ± 0.008 without; 95 % bootstrap CI of the difference [-0.014, +0.023]). With 469 test articles, differences below about 0.02 macro-F1 cannot be detected.
