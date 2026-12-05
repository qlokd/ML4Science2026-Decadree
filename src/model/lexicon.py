"""
Sentence-level lexicon features.

Two sources:
  1. the dictionaries of the existing tool (Outil interne/aid-gem_2025/dictionaries);
  2. a few extra hand-written cues per criterion (taken from the coding table).

They are used (a) as extra input features of the MIL model and (b) to explain
highlighted sentences ("mots-clés détectés").

The compiled lexicon is stored inside the model checkpoint, so prediction
does not need the shared folder.
"""

import re
from pathlib import Path

import numpy as np

from paths import SHARED_DIR
from text_utils import fold

DEFAULT_DICT_DIR = SHARED_DIR / "Outil interne" / "aid-gem_2025" / "dictionaries"

# dictionary file -> (feature name, criterion key, polarity)
# polarity: +1 cue for a good score, -1 cue for a bad score, 0 contextual
DICTIONARY_FEATURES = {
    "vocabulaire_violence.txt": ("vocab_violence", "vocabulaire", +1),
    "mention_feminicide.txt": ("feminicide", "vocabulaire", +1),
    "vocabulaire_minimisant.txt": ("vocab_minimisant", "vocabulaire", -1),
    "animalisant.txt": ("animalisant", "agresseur", -1),
    "sante mentale.txt": ("sante_mentale", "agresseur", -1),
    "substance psychotrope.txt": ("substance", "agresseur", -1),
    "culture du viol.txt": ("culture_du_viol", "mecanismes", +1),
    "sideration.txt": ("sideration", "mecanismes", +1),
    "en lien avec une affaire.txt": ("affaire_judiciaire", None, 0),
}

EXTRA_FEATURES = [
    ("rumeur", "validite", -1, [
        "apparemment", "semble-t-il", "semblerait", "selon nos informations",
        "selon certaines sources", "il se dit", "rumeur",
    ]),
    ("victime_doute", "victime", -1, [
        "prétendue victime", "soi-disant victime", "consentante", "aguicheuse",
        "allumeuse", "provoqué", "elle avait bu", "tenue légère", "affabulation",
        "fausses accusations", "mensonge", "ne s'est pas débattue", "avait accepté",
    ]),
    ("nationalite", "agresseur", -1, [
        "d'origine", "ressortissant", "requérant d'asile", "nationalité",
        "sans-papiers", "migrant", "étranger",
    ]),
    ("relation_pouvoir", "relation", +1, [
        "emprise", "ascendant", "hiérarchique", "supérieur", "patron",
        "employeur", "professeur", "entraîneur", "dépendance", "rapport de force",
        "position de pouvoir", "abus de pouvoir", "manipulation", "contrôle",
    ]),
    ("relation_egalite", "relation", -1, [
        "dispute", "querelle", "scène de ménage", "jalousie", "crise de couple",
        "conflit conjugal", "dispute conjugale", "drame passionnel", "amant",
    ]),
    ("mecanismes", "mecanismes", +1, [
        "emprise", "escalade", "contrôle coercitif", "cycle de la violence",
        "isolement", "systémique", "rapports de domination", "inégalités",
    ]),
    ("autres_violences", "autres_violences", +1, [
        "continuum", "violences sexistes", "violences faites aux femmes",
        "violences sexuelles", "violences domestiques", "à plusieurs reprises",
        "antécédents", "déjà condamné", "récidive", "phénomène", "fait de société",
    ]),
    ("expert", "citations", +1, [
        "expert", "experte", "spécialiste", "sociologue", "psychologue",
        "chercheur", "chercheuse", "professeure", "association", "fondation",
        "bureau de l'égalité", "centre lavi", "observatoire", "criminologue",
        "psychiatre", "brava", "solidarité femmes", "décadrée",
    ]),
    ("source_attribution", "sources", +1, [
        "selon", "a déclaré", "affirme", "témoigne", "témoignage", "raconte",
        "explique", "a indiqué", "a précisé", "dénonce", "rapporte",
    ]),
    ("source_victime", "sources", +1, [
        "la victime", "la plaignante", "la survivante", "son avocate", "la partie plaignante",
    ]),
    ("source_agresseur", "sources", 0, [
        "l'accusé", "le prévenu", "sa défense", "son avocat", "le suspect",
    ]),
    ("statistiques_mots", "statistiques", +1, [
        "statistique", "chaque année", "en moyenne", "office fédéral de la statistique",
        "ofs", "chiffres", "toutes les deux semaines", "une femme sur",
        "par an", "depuis le début de l'année", "sondage", "enquête nationale",
    ]),
    ("ressources_mots", "ressources", +1, [
        "lavi", "aide aux victimes", "ligne d'écoute", "permanence", "hotline",
        "violencequefaire", "main tendue", "centre d'accueil", "foyer",
        "numéro gratuit", "appelez", "en cas d'urgence", "besoin d'aide",
    ]),
]

# Regex cues (applied to the lowercased, non-folded sentence)
REGEX_FEATURES = [
    ("pourcentage", "statistiques", +1, r"\d+(?:[.,]\d+)?\s?(?:%|pour ?cent)"),
    ("nombre_victimes", "statistiques", +1,
     r"\b\d[\d' ]*\s+(?:femmes|victimes|féminicides|cas|plaintes|personnes|infractions)\b"),
    ("contact", "ressources", +1,
     r"(?:\b0\d{2}\s?\d{3}\s?\d{2}\s?\d{2}\b|\b0[89]\d{2}\s?\d{3}\s?\d{3}\b"
     r"|\b(?:117|143|144|147)\b|www\.|https?://|\.ch\b)"),
    ("guillemets", "sources", +1, r"[«“\"]"),
    # French conditional without a POS tagger: stem ending in e/r/d + r + ending
    # (aimerait, pourrait, voudrait) or an irregular stem (aurait, devrait, irait).
    # Imparfaits such as « déclarait » or « espérait » do not match.
    ("conditionnel", "validite", -1,
     r"\b(?:\w*[erd]|(?=aur|saur|devr|recevr|percevr|concevr|décevr)\w+?|i)r(?:ais|ait|ions|iez|aient)\b"),
]


def _term_regex(term: str) -> str:
    term = fold(term.replace("’", "'")).strip()
    parts = [re.escape(p) for p in term.split()]
    body = r"\s+".join(parts)
    # allow short inflectional suffixes (pluriel, féminin) on long-enough terms
    suffix = r"[a-z]{0,3}" if len(term) >= 4 else ""
    return rf"(?<![a-z0-9]){body}{suffix}(?![a-z0-9])"


def terms_pattern(terms: list[str]) -> str:
    return "|".join(_term_regex(t) for t in terms)


def read_dictionary(path: Path) -> list[str]:
    content = path.read_text(encoding="utf-8")
    return [t.strip() for t in content.splitlines() if t.strip()]


class Lexicon:
    """
    Named features, each with a criterion, a polarity and a regex applied to the
    folded sentence (dictionary terms) or to the lowercased sentence (raw regex).
    """

    def __init__(self, features: list[dict]):
        self.features = features
        self._compiled = [re.compile(f["pattern"]) for f in features]

    @classmethod
    def build(cls, dict_dir: Path = DEFAULT_DICT_DIR) -> "Lexicon":
        def feature(name, criterion, polarity, folded, pattern):
            return {"name": name, "criterion": criterion, "polarity": polarity, "folded": folded, "pattern": pattern}

        features = []
        for filename, (name, crit, pol) in DICTIONARY_FEATURES.items():
            path = Path(dict_dir) / filename
            terms = read_dictionary(path) if path.exists() else []
            if not terms:
                print(f"[lexicon] missing or empty dictionary {path}, skipped")
                continue
            features.append(feature(name, crit, pol, True, terms_pattern(terms)))
        features += [feature(name, crit, pol, True, terms_pattern(terms)) for name, crit, pol, terms in EXTRA_FEATURES]
        features += [feature(name, crit, pol, False, pattern) for name, crit, pol, pattern in REGEX_FEATURES]
        return cls(features)

    def __len__(self):
        return len(self.features)

    def analyze(self, sentence: str) -> tuple[np.ndarray, dict[str, list[str]]]:
        """Return (counts per feature, matched strings per feature name)."""
        texts = {True: fold(sentence.replace("’", "'")), False: sentence.lower()}
        counts = np.zeros(len(self.features), dtype=np.float32)
        matches = {}
        for i, (feature, regex) in enumerate(zip(self.features, self._compiled)):
            found = [m.group(0) for m in regex.finditer(texts[feature["folded"]])]
            if found:
                counts[i] = len(found)
                matches[feature["name"]] = found
        return counts, matches

    def analyze_article(self, sentences: list[str]) -> np.ndarray:
        """(n_sentences, n_features) count matrix."""
        if not sentences:
            return np.zeros((0, len(self)), dtype=np.float32)
        return np.stack([self.analyze(s)[0] for s in sentences])
