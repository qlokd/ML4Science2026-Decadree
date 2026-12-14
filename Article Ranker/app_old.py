
import streamlit as st
import fitz  # PyMuPDF
import re
import json
from datetime import datetime
from io import BytesIO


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

    return {
        "criterion_id": criterion_id,
        "criterion_name": criterion_name,
        "score": score,
        "sentence_type": (
            sentence_type if should_select else None
        ),
        "selected_sentences": selected_sentences
    }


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
    # STEP 5: JSON EXPORT
    # --------------------------------------------------------

    st.divider()

    st.header("Étape 4 — Exporter l'évaluation")

    if st.button(
        "Générer le fichier JSON",
        type="primary",
        use_container_width=True
    ):

        # Check that every criterion has a score
        all_scores_present = all(
            isinstance(item["score"], int)
            for item in evaluations
        )

        if not all_scores_present:
            st.error("Please evaluate all 12 criteria.")

        else:

            output = {
                "article": {
                    "text": anonymized_text
                },

                "evaluation": {
                    "date": datetime.now().isoformat(
                        timespec="seconds"
                    ),

                    "number_of_criteria": 12,

                    "scores": evaluations
                }
            }

            json_output = json.dumps(
                output,
                ensure_ascii=False,
                indent=4
            )

            st.success(
                "Evaluation successfully generated!"
            )

            st.subheader("Aperçu du fichier JSON")

            st.json(output)

            st.download_button(
                label="Télécharger le fichier JSON",
                data=json_output.encode("utf-8"),
                file_name="evaluation_article.json",
                mime="application/json",
                type="primary",
                use_container_width=True
            )


# ============================================================
# 7. RUN APPLICATION
# ============================================================

if __name__ == "__main__":
    main()
