
import streamlit as st
import fitz  # PyMuPDF
import re
import json
from datetime import datetime
from io import BytesIO
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment


# ============================================================
# 1. CONFIGURATION: EVALUATION CRITERIA
# ============================================================


CRITERIA = [
    {
        "id": 1,
        "name": "Vocabulaire",
        "sentence_type": "problematic"
    },
    {
        "id": 2,
        "name": "Sources",
        "sentence_type": "nice"
    },
    {
        "id": 3,
        "name": "Validité des informations",
        "sentence_type": "nice"
    },
    {
        "id": 4,
        "name": "Hiérarchisation de l'information",
        "sentence_type": None
    },
    {
        "id": 5,
        "name": "Description de la victime",
        "sentence_type": "problematic"
    },
    {
        "id": 6,
        "name": "Description de l'agresseur",
        "sentence_type": "problematic"
    },
    {
        "id": 7,
        "name": "Description de la relation entre les protagonistes",
        "sentence_type": "problematic"
    },
    {
        "id": 8,
        "name": "Mécanismes qui sous-tendent la violence",
        "sentence_type": "problematic"
    },
    {
        "id": 9,
        "name": "Statistiques",
        "sentence_type": "nice"
    },
    {
        "id": 10,
        "name": "Mention d'autres violences",
        "sentence_type": "nice"
    },
    {
        "id": 11,
        "name": "Citations",
        "sentence_type": "nice"
    },
    {
        "id": 12,
        "name": "Ressources proposées",
        "sentence_type": "nice"
    }
]


# ============================================================
# 2. PDF TEXT EXTRACTION
# ============================================================

def extract_pdf_text(pdf_file):

    pdf_bytes = pdf_file.read()

    document = fitz.open(
        stream=pdf_bytes,
        filetype="pdf"
    )

    pages = []

    for page in document:
        pages.append(page.get_text("text"))

    # Extract PDF metadata
    metadata = document.metadata or {}

    document.close()

    text = "\n\n".join(pages)

    return text, metadata


# ============================================================
# 3. TEXT ANONYMIZATION
# ============================================================

def anonymize_text(text):

    # Remove email addresses
    text = re.sub(
        r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b',
        '[EMAIL REMOVED]',
        text
    )

    # Remove ORCID identifiers
    text = re.sub(
        r'\b\d{4}-\d{4}-\d{4}-\d{3}[0-9X]\b',
        '[ORCID REMOVED]',
        text
    )

    # Remove DOI identifiers
    text = re.sub(
        r'\bdoi\s*:\s*\S+|https?://doi\.org/\S+',
        '[DOI REMOVED]',
        text,
        flags=re.IGNORECASE
    )

    # Remove common publication dates
    date_patterns = [
        r'(?im)^\s*(received|accepted|published|revised|online publication)\s*:.*$',
        r'(?im)^\s*(date of publication|publication date)\s*:.*$'
    ]

    for pattern in date_patterns:
        text = re.sub(pattern, '', text)

    # Remove common author and correspondence labels
    text = re.sub(
        r'(?im)^\s*(corresponding author|author contributions|'
        r'authors? contributions|author information)\s*:.*$',
        '',
        text
    )

    # Remove common journal citation headers
    text = re.sub(
        r'(?im)^\s*(journal|volume|issue|copyright|'
        r'issn|eissn)\s*:.*$',
        '',
        text
    )

    # Remove empty lines in excess
    text = re.sub(r'\n{3,}', '\n\n', text)

    return text.strip()


# ============================================================
# 4. SPLIT ARTICLE INTO SENTENCES
# ============================================================

def split_sentences(text):

    # Basic sentence segmentation
    # For advanced academic text, this can be replaced
    # with spaCy or another NLP sentence tokenizer.

    sentences = re.split(
        r'(?<=[.!?])\s+(?=[A-Z0-9\[])',
        text
    )

    sentences = [
        s.strip()
        for s in sentences
        if s.strip()
    ]

    return sentences


# ============================================================
# 5. EVALUATION INTERFACE
# ============================================================

def evaluate_criterion(criterion, sentences):

    criterion_id = criterion["id"]
    criterion_name = criterion["name"]
    sentence_type = criterion["sentence_type"]

    st.subheader(
        f"Criterion {criterion_id}: {criterion_name}"
    )

    score = st.radio(
        "Sélectionnez votre évaluation :",
        options=[-1, 0, 1],
        format_func=lambda x: {
            -1: "-1 : Négatif",
            0: "0 : Neutre",
            1: "1 : Positif"
        }[x],
        horizontal=True,
        key=f"score_{criterion_id}"
    )

    selected_sentences = []

    # Ask for sentences only under the specified conditions

    should_select = (
        sentence_type == "problematic" and score == -1
    ) or (
        sentence_type == "nice" and score == 1
    )

    if should_select:

        if sentence_type == "problematic":
            label = "Sélectionnez une ou plusieurs phrases problématiques :"
        else:
            label = "Sélectionnez une ou plusieurs phrases particulièrement pertinentes :"

        selected_sentences = st.multiselect(
            label,
            options=sentences,
            key=f"sentences_{criterion_id}",
            help="Vous pouvez sélectionner plusieurs phrases."
        )

    words_used = st.text_area(
        "Mots employés",
        placeholder="Notez ici des mots ou expressions courtes utilisés dans l'article...",
        key=f"words_{criterion_id}",
        height=90
    )

    comments = st.text_area(
        "Commentaires",
        placeholder="Expliquez brièvement la note attribuée à ce critère...",
        key=f"comments_{criterion_id}",
        height=110
    )

    return {
        "criterion_id": criterion_id,
        "criterion_name": criterion_name,
        "score": score,
        "sentence_type": (
            sentence_type if should_select else None
        ),
        "selected_sentences": selected_sentences,
        "mots_employes": words_used,
        "commentaires": comments
    }


# ============================================================
# 6. EXCEL EXPORT
# ============================================================

def safe_excel_text(value):
    """Prevent spreadsheet programs from interpreting user text as a formula."""
    value = str(value)
    if value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def create_excel(output):
    """Create a formatted Excel workbook using the pip-installable openpyxl."""
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Évaluation"
    article_sheet = workbook.create_sheet("Article")

    headers = [
        "ID du critère", "Critère", "Note", "Type de phrase",
        "Phrases sélectionnées", "Mots employés", "Commentaires"
    ]
    sheet.append(headers)

    for item in output["evaluation"]["scores"]:
        sheet.append([
            item["criterion_id"],
            safe_excel_text(item["criterion_name"]),
            item["score"],
            item["sentence_type"] or "",
            safe_excel_text("\n".join(item["selected_sentences"])),
            safe_excel_text(item["mots_employes"]),
            safe_excel_text(item["commentaires"])
        ])

    header_fill = PatternFill("solid", fgColor="17365D")
    header_font = Font(color="FFFFFF", bold=True)
    for cell in sheet[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(vertical="center")
    sheet.row_dimensions[1].height = 28
    for column, width in {"A": 18, "B": 45, "C": 12, "D": 20,
                          "E": 58, "F": 40, "G": 58}.items():
        sheet.column_dimensions[column].width = width
    for row in sheet.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        sheet.row_dimensions[row[0].row].height = 70
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions

    article_sheet.append(["Champ", "Valeur"])
    article_sheet.append(["Date de l'évaluation", output["evaluation"]["date"]])
    article_sheet.append(["Nombre de critères", output["evaluation"]["number_of_criteria"]])
    article_sheet.append([])
    article_sheet.append(["Texte de l'article", "Contenu"])

    for row_number in (1, 5):
        for cell in article_sheet[row_number]:
            cell.fill = header_fill
            cell.font = header_font
    article_sheet.column_dimensions["A"].width = 28
    article_sheet.column_dimensions["B"].width = 100

    # Excel cells have a maximum of 32,767 characters.
    text = output["article"]["text"]
    for start in range(0, len(text), 30000):
        part = text[start:start + 30000]
        row_number = 6 + start // 30000
        article_sheet.append([f"Partie {row_number - 5}", safe_excel_text(part)])
        article_sheet.cell(row_number, 2).alignment = Alignment(
            wrap_text=True, vertical="top"
        )
        article_sheet.row_dimensions[row_number].height = 100

    buffer = BytesIO()
    workbook.save(buffer)
    return buffer.getvalue()


# ============================================================
# 6. MAIN APPLICATION
# ============================================================

def main():

    st.set_page_config(
        page_title="Évaluation anonyme d'articles",
        page_icon="📄",
        layout="wide"
    )

    st.title("📄 Évaluation anonyme d'articles")

    st.write(
        """
        Importez un article scientifique au format PDF
        ou copiez-collez directement son texte.

        Le programme anonymisera le document et vous guidera
        dans l'évaluation selon 12 critères.
        """
    )

    st.divider()

    # --------------------------------------------------------
    # STEP 1: INPUT ARTICLE
    # --------------------------------------------------------

    st.header("Étape 1 — Importer un article")

    input_method = st.radio(
        "Choisissez votre méthode d'importation :",
        ["Importer un PDF", "Copier-coller le texte"],
        horizontal=True
    )

    original_text = ""
    pdf_metadata = {}

    if input_method == "Importer un PDF":

        uploaded_file = st.file_uploader(
            "Importer votre article au format PDF",
            type=["pdf"]
        )

        if uploaded_file is not None:

            try:
                original_text, pdf_metadata = (
                    extract_pdf_text(uploaded_file)
                )

                if not original_text.strip():
                    st.error(
                        "No text was extracted. "
                        "This may be a scanned PDF. "
                        "OCR is needed for this document."
                    )
                    return

                st.success("PDF successfully imported!")

            except Exception as e:
                st.error(f"PDF extraction error: {e}")
                return

    else:

        original_text = st.text_area(
            "Collez votre article ici :",
            height=300,
            placeholder="Collez le texte intégral de l'article..."
        )

    if not original_text.strip():
        st.info("Veuillez donner un article pour continuer.")
        return

    # --------------------------------------------------------
    # STEP 2: ANONYMIZATION
    # --------------------------------------------------------

    st.divider()

    st.header("Étape 2 — Anonymisation")

    anonymized_text = anonymize_text(original_text)

    if pdf_metadata:
        st.caption(
            "PDF metadata extracted for reference. "
            "It will not be included in the exported evaluation."
        )

    st.write(
        """
        Le texte ci-dessous a été automatiquement anonymisé.

        Veuillez vérifier attentivement le document et supprimer
        manuellement toute information permettant d'identifier
        l'auteur, la revue ou la date de publication.
        """
    )

    # Editable text allows manual corrections

    anonymized_text = st.text_area(
        "Article anonymisé (modifiable) :",
        value=anonymized_text,
        height=400,
        key="anonymized_article"
    )

    if not anonymized_text.strip():
        st.warning("The article text cannot be empty.")
        return

    st.success("Le texte anonymisé est prêt pour l'évaluation.")

    # --------------------------------------------------------
    # STEP 3: SENTENCE SEGMENTATION
    # --------------------------------------------------------

    sentences = split_sentences(anonymized_text)

    st.caption(
        f"Number of sentences detected: {len(sentences)}"
    )

    if not sentences:
        st.warning("No sentences were detected.")
        return

    # --------------------------------------------------------
    # STEP 4: EVALUATION
    # --------------------------------------------------------

    st.divider()

    st.header("Étape 3 — Évaluation des 12 critères")

    st.write(
        """
        For each criterion, select:
        - **-1:** Negative evaluation
        - **0:** Neutral evaluation
        - **1:** Positive evaluation

        Additional sentence selection will appear
        automatically when required.
        """
    )

    # Collect all evaluation results

    evaluations = []

    for criterion in CRITERIA:

        with st.expander(
            f"Criterion {criterion['id']} — "
            f"{criterion['name']}",
            expanded=(criterion["id"] == 1)
        ):

            result = evaluate_criterion(
                criterion,
                sentences
            )

            evaluations.append(result)

    # --------------------------------------------------------
    # STEP 5: JSON AND EXCEL EXPORT
    # --------------------------------------------------------

    st.divider()
    st.header("Étape 4 — Exporter l'évaluation")

    # Keep both downloads available after a Streamlit rerun.
    current_signature = json.dumps(
        {"text": anonymized_text, "scores": evaluations},
        ensure_ascii=False,
        sort_keys=True
    )

    if st.button(
        "Générer les fichiers JSON et Excel",
        type="primary",
        use_container_width=True
    ):
        all_scores_present = all(
            isinstance(item["score"], int)
            for item in evaluations
        )

        if not all_scores_present:
            st.error("Veuillez évaluer les 12 critères.")
        else:
            output = {
                "article": {
                    "text": anonymized_text
                },
                "evaluation": {
                    "date": datetime.now().isoformat(timespec="seconds"),
                    "number_of_criteria": 12,
                    "scores": evaluations
                }
            }

            try:
                excel_bytes = create_excel(output)
            except Exception as exc:
                st.error(f"Erreur lors de la création du fichier Excel : {exc}")
            else:
                st.session_state["generated_export"] = {
                    "signature": current_signature,
                    "output": output,
                    "json_bytes": json.dumps(
                        output, ensure_ascii=False, indent=4
                    ).encode("utf-8"),
                    "excel_bytes": excel_bytes
                }
                st.success("Les deux fichiers ont été générés !")

    export = st.session_state.get("generated_export")
    if export is not None:
        if export["signature"] != current_signature:
            st.info("L'évaluation a changé. Régénérez les fichiers pour inclure vos modifications.")
        else:
            st.subheader("Aperçu du fichier JSON")
            st.json(export["output"])

            col_json, col_excel = st.columns(2)
            with col_json:
                st.download_button(
                    label="Télécharger le fichier JSON",
                    data=export["json_bytes"],
                    file_name="evaluation_article.json",
                    mime="application/json",
                    use_container_width=True
                )
            with col_excel:
                st.download_button(
                    label="Télécharger le fichier Excel",
                    data=export["excel_bytes"],
                    file_name="evaluation_article.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True
                )


# ============================================================
# 7. RUN APPLICATION
# ============================================================

if __name__ == "__main__":
    main()
