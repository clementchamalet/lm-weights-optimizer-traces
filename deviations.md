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

Aucun à ce stade.
