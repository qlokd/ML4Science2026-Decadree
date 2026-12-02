"""
Dependency-free text helpers: accent folding and a French sentence splitter
that is good enough for news articles.
"""

import re
import unicodedata

PAYWALL_PATTERNS = [
    # Tamedia (24heures, TDG, ...) subscription banner
    r"Vous n'avez pas d'abonnement actif.*?Connexion & enregistrer\s*",
]

# Removed wherever they appear: cookie banners of web pages printed to PDF
# (bounded so that a missing end marker cannot eat the article), the Tamedia
# "Abo" marker in front of the title, and page furniture found in dozens to
# hundreds of articles (counts on the 2026-11 dataset).
# Help boxes such as "Victime ou témoin d'une agression sexuelle? - Police: 117 - LAVI" 
# are NOT removed: they are resources for the reader ("Ressources proposées").
_A = r"[’']"
BOILERPLATE_PATTERNS = [
    (r"(?:En poursuivant votre navigation sur ce site|Nous utilisons des cookies)"
     r".{0,600}?(?:Personnaliser les cookies|Tout accepter|Accepter)\s*", re.S),
    (r"^\s*Abo\s+(?=[A-ZÀ-Ý])", re.M),
    # Tamedia / 20 minutes footers and calls to readers (~520 and ~280 articles)
    (r"(?:\b(?:ATS|AFP|AFP/NXP)\s+)?Vous avez trouvé une erreur\s?\?\s*Merci de nous la signaler\.?", 0),
    (r"Une info à nous transmettre\s?\?\s*(?:Une histoire à nous raconter\s?\?\s*)?"
     r"(?:[ÉE]crivez-nous à \S+@\S+)?", 0),
    (r"Une histoire à nous raconter\s?\?\s*(?:[ÉE]crivez-nous à \S+@\S+)?", 0),
    (r"(?i:Votre avis\s+)?Avez-vous apprécié cet article\s?\?(?:\s*Oui\s+Non)?", 0),
    (r"\bon off i Une faute\s?\?\s*Signalez-la-nous\s?!", 0),
    (r"PUBLICITÉ\s+Rejouer la vidéo inRead invented by Teads", 0),
    (r"(?<![\w’'-])Publicité(?=\s+[A-ZÀ-Ý«])\s*(?:Votre publicité ici\s*)?", 0),
    (r"Ton opinion\s+Section commentaires désactivée.{0,300}?Règles de la communauté", re.S),
    (r"Cet article a été automatiquement importé de notre ancien système.{0,300}?formulaire de contact\.", re.S),
    (r"Nous suivre sur Google\s+Ajoutez .{0,40}? comme votre source préférée sur Google", 0),
    # embedded-content placeholders (~120 articles)
    (r"Le contenu qui place des cookies supplémentaires est affiché ici\.\s*", 0),
    (r"À ce stade, vous trouverez des contenus externes supplémentaires\.\s*", 0),
    (r"Si vous acceptez que des cookies soient placés.{0,300}?afficher directement le contenu externe\.\s*", re.S),
    # agency / aggregator notices
    (r"L" + _A + r"Agence France.Presse \(AFP\) est une agence mondiale d" + _A + r"information\.\s*"
     r"(?:C" + _A + r"est l" + _A + r"une des sources d" + _A + r"information internationale que 20 minutes utilise\.)?", 0),
    (r"Voir plus d" + _A + r"articles de Swissinfo dans vos résultats Google\.\s*(?:En savoir plus)?", 0),
    # RTS navigation bar in pages printed to PDF
    (r"À propos \| Radio Télévision Suisse", 0),
    (r"RECHERCHER Se connecter \| S" + _A + r"inscrire INFO SPORT CULTURE PLAY RADIO TV PROGRAMME TV MÉTÉO PLUS", 0),
]

ABBREVIATIONS = {
    "m", "mm", "mme", "mmes", "mlle", "dr", "pr", "prof", "me", "st", "ste",
    "etc", "cf", "env", "art", "al", "no", "n°", "vol", "p", "pp", "ch",
    "av", "bd", "j.-c", "ex", "resp", "min", "max", "tél", "tel", "fig",
}

# Split after . ! ? … (optionally followed by a closing quote or bracket)
# when followed by whitespace and an uppercase letter, a digit or an opening quote.
_BOUNDARY = re.compile(
    r"(?<=[.!?…])([»\"”)\]]*)\s+(?=[«\"“(\[A-ZÀ-ÖØ-Ý0-9])"
)
_WORD_BEFORE = re.compile(r"([\wÀ-ÿ°.-]+)\.$")


def fold(text: str) -> str:
    """Lowercase and strip accents (for dictionary matching)."""
    text = unicodedata.normalize("NFD", text.lower())
    return "".join(ch for ch in text if unicodedata.category(ch) != "Mn")


def strip_paywall(text: str) -> tuple[str, bool]:
    """Remove known paywall banners. Returns (text, had_paywall)."""
    had = False
    for pattern in PAYWALL_PATTERNS:
        new = re.sub(pattern, "", text, count=1, flags=re.S)
        if new != text:
            had = True
            text = new
    for pattern, flags in BOILERPLATE_PATTERNS:
        text = re.sub(pattern, "", text, flags=flags)
    return text.strip(), had


def normalize_for_dedup(text: str) -> str:
    text = fold(text)
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _split_paragraph(paragraph: str) -> list[str]:
    pieces = []
    start = 0
    for match in _BOUNDARY.finditer(paragraph):
        end = match.start() + len(match.group(1))
        candidate = paragraph[start:end]
        # Do not split after abbreviations ("M. Dupont") or initials ("J. Doe")
        last = _WORD_BEFORE.search(candidate)
        if last:
            word = last.group(1).lower().rstrip(".")
            if word in ABBREVIATIONS or (len(word) == 1 and word.isalpha()):
                continue
        pieces.append(candidate.strip())
        start = match.end()
    pieces.append(paragraph[start:].strip())
    return [p for p in pieces if p]


def split_sentences(
    text: str,
    min_words: int = 4,
    max_words: int = 120,
    max_sentences: int | None = None,
) -> list[str]:
    """
    Split an article into sentences.

    - paragraphs (blank lines) are always boundaries;
    - very short fragments are merged with the following sentence
      (typically a rubric or a title without final punctuation);
    - very long "sentences" (lists, missing punctuation) are cut on ';'
      or, failing that, into chunks of max_words words.
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n|\n", text) if p.strip()]

    raw = []
    for paragraph in paragraphs:
        raw.extend(_split_paragraph(paragraph))

    # Merge short fragments forward
    merged = []
    buffer = ""
    for sentence in raw:
        sentence = f"{buffer} {sentence}".strip() if buffer else sentence
        if len(sentence.split()) < min_words:
            buffer = sentence
            continue
        merged.append(sentence)
        buffer = ""
    if buffer:
        if merged:
            merged[-1] = f"{merged[-1]} {buffer}"
        else:
            merged.append(buffer)

    # Cut overly long sentences
    sentences = []
    for sentence in merged:
        words = sentence.split()
        if len(words) <= max_words:
            sentences.append(sentence)
            continue
        parts = [p.strip() for p in sentence.split(";") if p.strip()]
        for part in parts:
            part_words = part.split()
            for i in range(0, len(part_words), max_words):
                sentences.append(" ".join(part_words[i:i + max_words]))

    if max_sentences is not None:
        sentences = sentences[:max_sentences]
    return sentences
