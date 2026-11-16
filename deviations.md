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

## Étape 1

**E12. P1 réécrite avant tout entraînement de l'étape 1 (15 novembre 2026).** La thèse disait P1 « réfutée si ces statistiques séparent encore les budgets à ρ constant ». À η fixe, tenir ρ constant impose λ ∝ 1/D : une statistique qui sépare les budgets à ρ constant peut lire λ sans rien savoir de D. Le critère ne distinguait donc pas D de λ. P1 est réécrite comme une comparaison de modèles sur une grille budget × ρ (fonction de log D seul, de log ρ seul, de log λ seul, des deux), et le plan de l'étape 1 passe d'un bras à ρ constant (5 runs) à une grille de 5 budgets × 3 niveaux de ρ (12 cellules à entraîner par échelle). Les critères de la section 7 de la thèse sont réécrits dans le même sens. Fait avant le commit du préenregistrement de l'étape 1 et avant tout entraînement ; l'ancienne formulation reste citée dans la thèse.

**E13. Corrections de littérature qui touchent des documents déjà commités (15 novembre 2026).** Détail dans `litterature.md`, section E.
- Le rapport de l'étape 0 (section 6.1) dit que Liu et al. (2026) avaient vérifié le plancher « à taux constant ». C'est incomplet : ils comparent aussi le plancher d'OLMoE-1B-7B à Σηₜλ de sa recette publiée. Le rapport de l'étape 0 n'est pas régénéré ; la thèse et le registre sont corrigés.
- Le registre présentait le bras à ρ constant comme « le régime bien réglé » (C1). Bergsma et al. (arXiv 2505.13738) trouvent que le τ optimal décroît avec D/N, donc que le ρ optimal croît. La grille de l'étape 1 n'en dépend pas ; l'interprétation, si.
- Deux formulations de la section 3 de la thèse étaient plus fortes que leurs sources ; elles sont réécrites.

**E14. Trois défauts de l'étape 0 corrigés avant les entraînements.**
- Le test de non-déterminisme MPS écrivait dans un fichier suivi par git (`calibrage/non_determinisme_mps_test.json`). Il écrit maintenant dans son dossier temporaire. Le fichier de l'étape 0 reste dans le dépôt comme trace de cette étape ; il n'est plus réécrit.
- Le passage de la suite de tests est enregistré par `scripts/enregistrer_tests.py` (commit, état de l'arbre, résultat, vérification qu'aucun fichier suivi n'est modifié, mesure du non-déterminisme) dans `verifications/tests/`. Le lanceur refuse de démarrer sans enregistrement réussi pour le code d'entraînement courant.
- Chaque run écrit `lancement.json` : commit, liste des fichiers suivis modifiés et des fichiers non suivis, à chaque lancement ou reprise.

Ces changements touchent `tests/` et `scripts/lancer.py`. Le code d'entraînement (`src/odometre`), la recette (`configs/etape0.yaml`) et les dépendances (`uv.lock`) sont identiques au commit `7d38e3f` ; l'analyse le vérifie par leurs empreintes git.

**E15. Entraînements lancés depuis un worktree git.** Le travail se fait dans un worktree du dépôt (branche `etape-1`). Le corpus préparé (`data/`, hors git) est lu par un lien symbolique vers le dossier principal ; l'environnement Python est recréé hors ligne à partir de `uv.lock`. Les versions enregistrées par chaque run (`config.json`) permettent de vérifier qu'elles sont celles de l'étape 0.

**E16. Estimateur à plusieurs statistiques : limite constatée et variante exploratoire ajoutée (15 novembre 2026).** Constaté sur données synthétiques (`tests/test_grille.py`), pendant l'entraînement de la première cellule et avant toute analyse d'un résultat de l'étape 1. L'estimateur préenregistré (section 5.3, point 2) choisit ses statistiques par transfert d'un niveau d'étalonnage à l'autre. Dans un seul niveau, ρ est constant : le coefficient d'une statistique qui lit ρ n'y est pas identifiable. Cet estimateur ne peut donc retenir que des statistiques dont le lien à D se transporte tel quel d'une recette à l'autre ; il ne peut pas trouver une paire « lecteur de ρ + lecteur de λ », même quand elle donne D exactement. Il est gardé tel que préenregistré, et c'est lui qui entre dans la décision. Ajout, **hors décision** : une variante exploratoire (`multi_groupe`), même forme linéaire, au plus deux statistiques, choisies par recherche exhaustive et validation croisée sur les groupes de graine, les deux niveaux d'étalonnage réunis. Elle peut trouver la paire, au prix d'un risque de surapprentissage plus élevé (2 211 paires candidates pour 30 modèles). Si elle seule survit, la décision préenregistrée reste celle des estimateurs préenregistrés et le rapport le dit.

**E17. Chaîne d'entraînement interrompue puis relancée détachée (15 novembre 2026).** La chaîne lancée à 17:42 tournait comme tâche de fond d'un terminal. Elle a été tuée à 20:21 à la fermeture de ce terminal, au pas 900 sur 2 000 de `r025_b02_g0` ; aucun fichier `ARRET` n'était posé et aucun contrôle de santé n'avait échoué. Le run reprend à son dernier checkpoint par la reprise prévue du code d'entraînement ; `lancement.json` enregistre la reprise. La chaîne est désormais lancée détachée du terminal (même commande, mêmes scripts) ; son numéro de processus est dans `journaux/etape1.pid`. L'arrêt par `ARRET` et `ARRET_IMMEDIAT` est inchangé.

Constat joint, sans changement de protocole : les runs sont plus lents que l'estimation du préenregistrement (durées dans `journaux/etape1.log` et dans chaque `resultat.json`). Le plafond de 27 h reste appliqué par le lanceur ; s'il est atteint avant la fin de l'échelle 2, l'analyse portera sur les échelles complètes, comme prévu à la section 2 du préenregistrement.

**E18. Plafond de temps d'entraînement relevé (15 novembre 2026).** Le préenregistrement (section 2) fixait un plafond de 27 h, fixé comme contrainte de machine et non comme règle d'analyse. Les runs étant plus lents que prévu (E17), l'échelle 2 n'aurait pas tenu dans ce plafond. Il a été levé le 15 novembre au soir, avant la fin de l'échelle 0 et avant toute analyse : le garde-fou du lanceur passe de 27 h à 40 h (`configs/plan_etape1.yaml`). Rien d'autre ne change : mêmes cellules, mêmes λ, mêmes graines, même ordre, mêmes contrôles de santé. Le lanceur en cours a lu l'ancien plafond ; le nouveau s'applique à partir du prochain appel du lanceur (au plus tard au début de l'échelle 2).

**E17, suite (16 novembre 2026).** Le 16 novembre, le Mac a été débranché et son capot fermé pendant le run `r1_b08_g2` : mise en veille de 17:22 à 17:48 environ (journal `pmset`), `caffeinate -s` n'empêchant la veille que sur secteur. Le processus a été suspendu puis a repris seul, sans reprise au checkpoint ; la durée enregistrée de ce run inclut la veille. Par ailleurs, la plupart des runs ont été lancés alors que les sorties de runs précédents n'étaient pas encore commitées : `lancement.json` l'enregistre (`arbre_propre` faux, `arbre_propre_hors_sorties_de_runs` vrai) ; aucun lancement n'a eu de fichier suivi modifié ni de fichier non suivi hors de `runs/`.

**E19. Ajouts au script d'analyse après lecture des résultats (16 novembre 2026).** L'analyse préenregistrée a été exécutée une première fois telle que commitée avant les résultats (commit `7c06969` et antérieurs pour le script). Après lecture de sa sortie, deux descriptions ont été ajoutées à `scripts/analyser_etape1.py` : le nombre d'estimations ramenées à une borne de [0,5× ; 32×] pour chaque estimateur, et l'erreur signée moyenne par niveau de test et par budget pour l'inversion de la perte et l'estimateur à plusieurs statistiques. Un libellé du tableau des critères a été corrigé (affichage). Ces ajouts ne modifient aucune estimation, aucun seuil, aucun classement ni la décision ; les valeurs de la première exécution sont inchangées. Le texte d'interprétation du gabarit a été écrit après les résultats, comme prévu.
