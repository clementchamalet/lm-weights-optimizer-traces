# Plancher de Pythia, toutes tailles, tous les fichiers de chaque révision

Produit par `uv run python scripts/etendre_pythia.py`. ρ̂ = −ln médiane(‖wₜ‖/‖w₀‖) sur les lignes de remplissage, contre le fichier de step0 de plus grande norme ; ρ publié = λ·Σηₜ avec la courbe codée de gpt-neox. Un fichier porte le modèle final si son ρ̂ égale celui de la révision finale à 0.0001 près ; les écarts sont calculés sur les autres fichiers (relatifs à ρ ≥ 0.01, absolus en dessous).

| Modèle | lignes | révisions | fichiers | ρ final | écart relatif max | écart absolu max (ρ < 0,01) | écart final | lecture usuelle de l'article (max) | fichiers portant le modèle final | révisions touchées | dont model.safetensors |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pythia-14m | 27 | 154 | 308 | 7.401 | 0.08 % | 1.4e-04 | 0.014 % | 6.6 % | 0 | 0 | 0 |
| pythia-31m | 27 | 154 | 308 | 7.401 | 0.07 % | 1.4e-04 | 0.012 % | 6.6 % | 0 | 0 | 0 |
| pythia-70m | 27 | 154 | 308 | 7.401 | 0.17 % | 1.4e-04 | 0.028 % | 6.6 % | 0 | 0 | 0 |
| pythia-160m | 27 | 154 | 308 | 4.441 | 0.32 % | 8.5e-05 | 0.028 % | 6.6 % | 0 | 0 | 0 |
| pythia-410m | 27 | 154 | 308 | 2.220 | 0.15 % | 1.7e-04 | 0.029 % | 6.6 % | 0 | 0 | 0 |
| pythia-1b | 27 | 154 | 308 | 1.850 | 0.33 % | 1.3e-03 | 0.003 % | 6.6 % | 0 | 0 | 0 |
| pythia-1.4b | 27 | 154 | 308 | 1.480 | 0.38 % | 1.6e-04 | 0.033 % | 6.6 % | 0 | 0 | 0 |
| pythia-2.8b | 27 | 154 | 344 | 1.184 | 0.13 % | 9.1e-05 | 0.030 % | 6.6 % | 133 | 85 | 85 |
| pythia-6.9b | 155 | 154 | 154 | 0.888 | 0.33 % | 2.1e-04 | 0.033 % | 6.6 % | 0 | 0 | 0 |
| pythia-12b | 411 | 154 | 154 | 0.888 | 0.40 % | 2.2e-04 | 0.030 % | 6.6 % | 2 | 2 | 0 |
| pythia-70m-deduped | 27 | 154 | 308 | 7.401 | 0.16 % | 1.4e-04 | 0.026 % | 6.6 % | 0 | 0 | 0 |
| pythia-160m-deduped | 27 | 154 | 308 | 4.441 | 0.14 % | 8.5e-05 | 0.027 % | 6.6 % | 0 | 0 | 0 |
| pythia-410m-deduped | 27 | 154 | 308 | 2.220 | 0.16 % | 1.7e-04 | 0.030 % | 6.6 % | 0 | 0 | 0 |
| pythia-1b-deduped | 27 | 154 | 308 | 1.850 | 0.24 % | 1.4e-04 | 0.035 % | 6.6 % | 154 | 153 | 1 |
| pythia-1.4b-deduped | 27 | 154 | 308 | 1.480 | 0.15 % | 1.6e-04 | 0.031 % | 6.6 % | 151 | 148 | 3 |
| pythia-2.8b-deduped | 27 | 154 | 228 | 1.184 | 0.13 % | 9.1e-05 | 0.030 % | 6.6 % | 0 | 0 | 0 |
| pythia-6.9b-deduped | 155 | 154 | 154 | 0.888 | 0.33 % | 2.1e-04 | 0.031 % | 6.6 % | 0 | 0 | 0 |
| pythia-12b-deduped | 411 | 154 | 154 | 0.888 | 0.33 % | 2.1e-04 | 0.031 % | 6.6 % | 0 | 0 | 0 |

Total : 4884 fichiers, 2772 révisions ; 440 fichiers portent le modèle final (10 empreintes LFS distinctes, 318 identiques à un fichier de la révision finale), à 388 révisions de 4 modèles ; révisions sans aucun fichier conforme : 18.
