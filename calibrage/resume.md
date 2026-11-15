# Calibrage : pilotes

Produit par `uv run python scripts/resume_calibrage.py`. Ne pas modifier à la main.

| Pilote | η_pic | λ | Pas | ρ | Perte d'éval. (nats) | ± err. type | Perte d'entraînement (100 derniers pas) | Débit (tok/s) | Durée (min) | Écart au produit Π(1−ηλ) |
|---|---|---|---|---|---|---|---|---|---|---|
| pilote_eta1e-3 | 0.001 | 0.5 | 2000 | 0.5005 | 5.8048 | 0.0094 | 5.8189 | 9912 | 13.8 | 7.3e-07 |
| pilote_eta2e-3 | 0.002 | 0.25 | 2000 | 0.5005 | 5.7314 | 0.0095 | 5.7388 | 8999 | 15.2 | 7.3e-07 |

Différence appariée de perte d'évaluation, pilote_eta1e-3 − pilote_eta2e-3, sur les mêmes 4096 fenêtres : +0.0734 ± 0.0006 nats (erreur type).

Règle du préenregistrement (section 8, point 3) : on garde la perte la plus basse, soit **pilote_eta2e-3**.

Débit moyen sur les pilotes : 9433 tokens/s. À ce débit, 110 unités de 4 096 000 tokens demandent 13.3 h.

Non-déterminisme MPS sur le mini-modèle des tests (300 pas, `tests/test_apprentissage.py`) : écart relatif de norme entre deux lancements à graine égale 2.4e-05, contre 1.59 entre deux graines.
