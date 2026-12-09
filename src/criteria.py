"""
The 12 DécadréE criteria, in the order used in the preprocessed JSON files.
The definitions are copied word for word from the "table de codage" sheet of
the 2023 and 2024 coding files (identical in both years, the years of the test
set). Only typos fixed ("le titre est le chapeau" -> "et", a missing space).
Older sheets lack the end of
the "agresseur" 1 definition and the extra columns that the coders fill for
"agresseur" and "mécanismes" (sub_criteria).

Label convention (human coding):  1 = good, 0 = ambiguous / partial,
-1 = problematic or missing. Internally we use class indices 0, 1, 2
for the labels -1, 0, 1.
"""

LABELS = [-1, 0, 1]
LABEL_TO_IDX = {-1: 0, 0: 1, 1: 2}
IDX_TO_LABEL = {v: k for k, v in LABEL_TO_IDX.items()}
IGNORE_INDEX = -100

# kind:
#   "problem"  -> a low score is caused by something written in the text
#                 (we highlight the passages responsible)
#   "presence" -> a low score means something is missing
#                 (we show supporting passages when present, a suggestion otherwise)
CRITERIA = [
    {
        "name": "Le vocabulaire",
        "key": "vocabulaire",
        "kind": "problem",
        "codebook": {
            1: "L’article contient un vocabulaire de la violence (ex. féminicide, viol, violence conjugale).",
            0: "L’article contient un vocabulaire ambigu et/ou un mélange (ex. drame, féminicide et drame passionnel).",
            -1: "L’article contient un vocabulaire amoureux ou de la séduction et/ou minimisant et réducteur (ex. drame passionnel, jeux érotique, caresse bucale).",
        },
    },
    {
        "name": "Les sources",
        "key": "sources",
        "kind": "presence",
        "codebook": {
            1: "L’article croise la version de la victime, de l’agresseur et une version d’expert-e-s.",
            0: "L’article croise la version de la victime et de l’agresseur / ou contient la version de la victime.",
            -1: "L’article ne contient que la version de l'agresseur.",
        },
    },
    {
        "name": "La validité des informations",
        "key": "validite",
        "kind": "problem",
        "codebook": {
            1: "Le journaliste peut affirmer 100% des informations données.",
            0: "Le journaliste peut affirmer 75% des informations données.",
            -1: "Le journaliste peut affirmer 50% des informations données.",
        },
    },
    {
        "name": "Hiérarchisation de l’information",
        "key": "hierarchisation",
        "kind": "problem",
        "codebook": {
            1: "Le titre et le chapeau mentionnent les violences.",
            0: "Le titre et/ou le chapeau ne mentionnent pas les violences.",
            -1: "Le titre et/ou le chapeau mentionnent des informations ambiguës sur le contexte ou tendent à choquer.",
        },
    },
    {
        "name": "La description de la victime",
        "key": "victime",
        "kind": "problem",
        "codebook": {
            1: "Ni la légitimité de la parole de la victime, ni son comportement ne sont remis en cause.",
            0: "Le comportement de la victime est décrit de manière ambiguë dans l’article.",
            -1: "L’article remet en cause la légitimité de la parole de la victime.",
        },
    },
    {
        "name": "La description de l’agresseur",
        "key": "agresseur",
        "kind": "problem",
        "codebook": {
            1: "L’auteur est décrit comme un homme « normal » et son comportement n’est pas excusé – on ne mentionne pas de traits spécifiques l’aliénant.",
            0: "La description de l’auteur contient des termes ambigus (prédateur/ mention de l’alcool, de la drogue, mention de la nationalité).",
            -1: "La description de l’auteur participe à l’excuser (perte de contrôle à cause de l’émotion, de pulsions, de drogues, d’alcool, de maladie).",
        },
        "sub_criteria": [
            "mention de la nationalité de l’auteur",
            "mention de la santé mentale de l’auteur (ex. malade, pervers)",
            "mention de la consommation de substance psychotrope pour l’auteur",
            "mention d’élément animalisant (ex. prédateur, pulsion)",
        ],
    },
    {
        "name": "La description de la relation entre les protagonistes",
        "key": "relation",
        "kind": "problem",
        "codebook": {
            1: "La relation de pouvoir entre les protagonistes est clairement mentionnée (ex. ascendance, possibilité de pression).",
            0: "La relation de pouvoir entre les protagonistes n’est pas mentionnée.",
            -1: "Les protagonistes sont mis à un pied d’égalité.",
        },
    },
    {
        "name": "Les mécanismes qui sous-tendent les violences",
        "key": "mecanismes",
        "kind": "presence",
        "codebook": {
            1: "Les mécanismes amenant à l’escalade des violences et l’emprise de l’agresseur est décrit clairement.",
            0: "Les mécanismes amenant à l’escalade des violences n’est pas mentionné clairement.",
            -1: "L’article ne fait pas mention de violence.",
        },
        "sub_criteria": [
            "mention du continuum des violences/escalade",
            "mention du phénomène de sidération",
            "mise en lien avec la culture du viol/sexisme/d’objetisation",
        ],
    },
    {
        "name": "Les statistiques",
        "key": "statistiques",
        "kind": "presence",
        "codebook": {
            1: "Des statistiques mettant en perspective les violences en général comme un fait de société sont utilisées.",
            0: "Des statistiques mettant en perspective un seul type de violence sont utilisées.",
            -1: "Aucune statistique n’est présentes dans l’article.",
        },
    },
    {
        "name": "La mention d’autres violences",
        "key": "autres_violences",
        "kind": "presence",
        "codebook": {
            1: "L’article inclut la violence citée dans un mécanisme d’ampleur contenant toutes les violences sexistes ou diverses formes.",
            0: "L’article cite quelques violences passées du même type ou dans la même affaire.",
            -1: "L’article ne cite pas d’autres violences sexistes.",
        },
    },
    {
        "name": "Citations",
        "key": "citations",
        "kind": "presence",
        "codebook": {
            1: "L’article interroge un-e expert-e des violences sexistes.",
            0: "L’article mentionne un-e expert-e / association / institution travaillant sur la question des violences sexistes.",
            -1: "L’article ne fait aucune référence aux personnes / associations / institutions travaillant sur la question des violences sexistes.",
        },
    },
    {
        "name": "Ressources proposées",
        "key": "ressources",
        "kind": "presence",
        "codebook": {
            1: "L’article mentionne un numéro d’aide / site internet aux éventuelles victimes (encadré, numéro, lien direct).",
            0: "L’article mentionne indirectement une ressource pouvant aider les éventuelles victimes (texte de loi, organisation aidant, etc…).",
            -1: "L’article ne mentionne aucun élément informatif pour les éventuelles victimes.",
        },
    },
]

# Which sentences to show for each predicted label, per criterion:
#   problem_labels  -> highlight what pulls the score DOWN (something written in the text)
#   evidence_labels -> show what SUPPORTS the label (something present in the text)
# Labels in neither set mean "something is missing": nothing to highlight,
# only the suggestion. E.g. "relation" 0 = the power relation is not mentioned
# (absence), whereas -1 = the protagonists are put on an equal footing (in the text).
HIGHLIGHT = {
    "vocabulaire":      ({-1, 0}, set()),
    "sources":          ({-1}, {0, 1}),
    "validite":         ({-1, 0}, set()),
    "hierarchisation":  ({-1, 0}, set()),
    "victime":          ({-1, 0}, set()),
    "agresseur":        ({-1, 0}, set()),
    "relation":         ({-1}, {1}),
    "mecanismes":       (set(), {1}),
    "statistiques":     (set(), {0, 1}),
    "autres_violences": (set(), {0, 1}),
    "citations":        (set(), {0, 1}),
    "ressources":       (set(), {0, 1}),
}
for _c in CRITERIA:
    _c["problem_labels"], _c["evidence_labels"] = HIGHLIGHT[_c["key"]]

CRITERION_NAMES = [c["name"] for c in CRITERIA]
CRITERION_KEYS = [c["key"] for c in CRITERIA]
N_CRITERIA = len(CRITERIA)
N_CLASSES = len(LABELS)

# Final classification from the mean of the 12 criteria ("classement final").
# The codebook gives 1: [0.49, 1], 2: [0.09, 0.5], 3: [-0.49, 0], 4: [-1, -0.5];
# we resolve the overlaps/gaps with the thresholds below.
FINAL_CLASSES = {
    1: "L'article décrit la violence de manière objective et neutre et participe à une démarche de sensibilisation.",
    2: "L'article décrit la violence de manière objective et neutre.",
    3: "L'article contient des éléments problématiques, mais démontre un effort dans le traitement des violences.",
    4: "L'article contient des éléments problématiques et participe à justifier ces violences.",
}


def final_class(mean_score: float) -> int:
    if mean_score >= 0.49:
        return 1
    if mean_score >= 0.09:
        return 2
    if mean_score > -0.5:
        return 3
    return 4


def normalize_name(name: str) -> str:
    """Make criterion names robust to apostrophe variants."""
    return name.replace("'", "’").strip()


NAME_TO_INDEX = {normalize_name(n): i for i, n in enumerate(CRITERION_NAMES)}
