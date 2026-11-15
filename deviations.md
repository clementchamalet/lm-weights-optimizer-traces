# Écarts

Écarts à la thèse, au plan de travail et aux préenregistrements. Chaque entrée dit ce qui était prévu, ce qui a été fait et pourquoi.

## Par rapport au plan de travail

**E1. Préenregistrement en deux temps.** Prévu : écrire le préenregistrement (point 3) avant le code et le calibrage (points 4 et 5), configuration exacte comprise. Fait : la version 1 (statistiques, analyse, seuils, critères de chaîne cassée) est commitée avant tout entraînement, pilotes compris ; la configuration exacte est ajoutée après le calibrage et commitée avant le premier run de l'étape 0. Raison : la configuration dépend du débit mesuré et des pilotes ; fixer les seuils avant même les pilotes est plus strict que l'ordre demandé.

**E2. Amendement du préenregistrement avant tout entraînement.** L'estimateur « poids seuls » du plancher (quantile à 0,5 % des normes de lignes) biaisait ρ̂ de +0,11 sur une matrice synthétique à réponse connue. Remplacé par un estimateur en deux temps (quantile puis médiane de l'amas). Aucun modèle n'avait été entraîné à ce moment.

**E3. Corpus plus petit que l'enveloppe autorisée.** Autorisé : 3 Go. Téléchargé : 2 fragments d'OpenWebText sur 80, 0,58 Go. Suffisant pour le plus gros budget en passage unique (voir préenregistrement, section 2).

**E4. Texte de référence de même distribution que le corpus d'entraînement.** La thèse (6.2) demande des fréquences estimées sur un corpus de référence générique. Ici la référence est un ensemble de documents d'OpenWebText disjoint de l'entraînement : c'est le cas favorable. La sensibilité à une référence d'une autre distribution n'est pas mesurée à l'étape 0.

**E5. Mesure de débit interrompue.** Le premier banc de débit (`scripts/debit.py`) a été arrêté (échauffement de la machine, MacBook Air sans ventilateur) ; il n'a pas produit de fichier de résultats. Le débit retenu est celui des deux pilotes (`calibrage/resume.md`). Les entraînements ont été lancés après décision explicite pour une pleine charge.

## Par rapport à la thèse

**E6. Taille du modèle.** Dans la plage de 10 à 50 M de paramètres (30,5 M), mais 25,7 M sont les deux matrices d'embeddings (vocabulaire GPT-2 de 50 257 tokens, d = 256). Le corps du réseau ne compte que 4,7 M de paramètres. Garder le vocabulaire complet est un choix : il fournit la queue de tokens rares et jamais vus dont P2 a besoin.

**E7. Weight decay « partout » pris au pied de la lettre.** Il s'applique aussi aux gains des LayerNorm. Le modèle n'a aucun biais. Beaucoup de recettes publiques excluent les gains et les biais.

## Par rapport au préenregistrement

**E8. Dernier run interrompu puis repris.** `b16_g2` (budget 16×, échelle 2) a été arrêté au pas 12 153 sur 16 000, dix secondes après un checkpoint, pour libérer la machine, puis repris depuis ce checkpoint environ une heure et demie plus tard. Sur CPU, un run repris est identique bit à bit à un run d'une traite (`tests/test_courbe_donnees.py::test_reprise_identique`) ; sur MPS ce n'est pas garanti, comme pour deux lancements à graine égale. Sa perte d'évaluation est proche de celles des deux autres graines du même budget (valeurs dans `rapports/etape-0-tableaux.md`) ; rien ne le distingue, mais rien ne prouve non plus que l'interruption soit sans effet. Le contrôle périodique lancé pendant les runs (`scripts/controle.sh`) ne fait que lire les fichiers.

**E9. Choix d'analyse que le préenregistrement ne fixait pas.**
- Courbe d'étalonnage (A5) : hors de l'intervalle couvert par les moyennes, l'estimation prolonge linéairement le dernier segment. Pour une statistique qui plafonne, cela produit de grandes erreurs maximales ; elles sont rapportées telles quelles.
- Le front de maturation et l'estimateur par comptage entrent dans le tableau de séparation sous forme logarithmique (log₁₀ de la fréquence, log₂ de D̂).
- Le plancher « poids seuls » et le ρ̂ qui s'en déduit sont deux lignes du tableau pour une même information ; le rapport le dit. Le nombre de statistiques « qui séparent » compte les deux.
- La règle de saturation est appliquée à toutes les statistiques, y compris les non monotones, pour lesquelles elle n'a pas de sens clair ; le rapport le dit.
- L'écart de perte du contrôle à λ faible est donné en différence appariée avec le run de même graine, en plus de l'écart à la moyenne des trois graines.

**E10. Critère 8 (tests au commit des runs).** Constaté à la main : `uv run pytest` passait au commit `7d38e3f`, celui qu'enregistrent les 17 runs, et `src/` et `tests/` n'ont pas changé depuis. Ce n'est pas enregistré par un script.

**E11. Débit.** La section 8 prévoyait une mesure du débit soutenu ; elle vient des deux pilotes (27 min au total), pas d'un banc dédié. L'estimation de 13 h s'est vérifiée (`rapports/etape-0.md`, section 2).
