"""Écrit carte.md : la carte de l'identifiable, une ligne par grandeur, à partir des valeurs des rapports.

Usage : uv run python scripts/generer_carte.py
Lit : rapports/etape-0-valeurs.json, rapports/etape-2-valeurs.json (dont la partie A et la revue de l'étape 2),
      rapports/etape-3-valeurs.json, rapports/etape-3-a-valeurs.json, verifications/revue-etape-3.json et
      rapports/etape-4-valeurs.json, rapports/etape-5-valeurs.json et rapports/etape-6-valeurs.json s'ils existent.
Aucun chiffre n'est écrit à la main : tous viennent de ces fichiers.
"""
import json
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
RAP = RACINE / "rapports"


def lire(nom: str) -> dict | None:
    f = RAP / nom
    return json.loads(f.read_text()) if f.exists() else None


def lire_revue() -> dict | None:
    f = RACINE / "verifications" / "revue-etape-3.json"
    return json.loads(f.read_text()) if f.exists() else None


def f2(x, spec=".2f") -> str:
    if x is None:
        return "—"
    return format(x, spec).replace(".", ",").replace("-", "−")


def main() -> None:
    e0, e2 = lire("etape-0-valeurs.json"), lire("etape-2-valeurs.json")
    e3a, e3 = lire("etape-3-a-valeurs.json"), lire("etape-3-valeurs.json")
    E, A = e2["est"], e2["A"]["jeux"]

    def rec(cle, R, champ="mediane"):
        return E[cle]["par_recette"][R][champ]

    def trois(cle):
        return " / ".join(f2(rec(cle, R)) for R in "ABC")

    L = ["# Carte de l'identifiable", "",
         "Ce que les poids d'un modèle fini donnent, et ne donnent pas, selon la recette. Plan de l'article. "
         "Produit par `uv run python scripts/generer_carte.py` à partir des valeurs des rapports ; aucun chiffre n'est écrit à la main. "
         f"Erreurs sur D en doublements, |log₂(D̂/D)|, médianes sur les modèles indiqués. Modèle de {f2(e0['parametres'] / 1e6, '.1f')} M de paramètres, "
         "OpenWebText, cosinus jusqu'à zéro, AdamW. A : ρ = 2 ; B : η / 2 ; C : gains sans weight decay ; grille : λ seul varie, ρ ∈ {0,25 ; 1 ; 4}.", "",
         "| Grandeur | Ce qui la lit | Recette | Erreur | Étape |", "|---|---|---|---|---|"]

    # ρ : erreur médiane et maximale par recette à ρ ≥ 1, et sa cause (revue de l'étape 3, R3 ; deviations.md, E40)
    if e3a:
        r = e3a["rho"]
        par = []
        for R in ("grille", "A", "B", "C"):
            x = [abs(m["rho_poids"] / m["rho"] - 1) for m in e3a["runs"] if m["recette"] == R and m["rho"] >= 1 - 1e-9]
            x.sort()
            med = x[len(x) // 2] if len(x) % 2 else 0.5 * (x[len(x) // 2 - 1] + x[len(x) // 2])
            par.append(f"{R} {f2(100 * med, '.1f')} / {f2(100 * max(x), '.1f')} %")
        L.append(f"| ρ = λ·Σηₜ | plancher des lignes d'embedding jamais vues, poids seuls (estimateur en deux temps) | non liés, weight decay sur les embeddings ; ρ ≥ 1 | "
                 f"erreur relative médiane / maximale : {' ; '.join(par)} ; à ρ = 0,25 jusqu'à {f2(100 * r['erreur_relative_max_rho_lt_1'], '.0f')} %. "
                 f"Cause : biais de n̂₀ par les faux positifs, plus fort à petit η (revue de l'étape 3, R3) | 0, 3 (partie A) |")
    else:
        L.append(f"| ρ = λ·Σηₜ | plancher des lignes d'embedding jamais vues, poids seuls (estimateur en deux temps) | non liés, weight decay sur les embeddings | "
                 f"erreur relative max {f2(100 * e0['rho_poids_erreur_relative_max_rho_ge_2'], '.1f')} % à ρ ≥ 2, {f2(100 * e0['rho_poids_erreur_relative_max_rho_lt_1'], '.0f')} % à ρ < 1 (15 modèles) | 0 |")
    L.append(f"| ρ, version exacte | même plancher, lignes de compte nul connu | idem | erreur absolue max {f2(e0['rho_exact_erreur_max'], '.4f')} | 0 |")

    # λ, η
    L.append(f"| λ, traitement des gains | normes repliées de Q et K : « mesure de la recette » | grille ; C | sur C, la norme repliée de Q surestime D de "
             f"{f2(rec('seule:replie:q.frobenius', 'C'))} doublement en médiane : elle suit le weight decay des gains | 1, 2 |")
    L.append(f"| η | aucune statistique isolée ; les normes brutes de Q et K baissent quand η est divisé par deux à (D, λ) égaux | A contre B | "
             f"estimateur brut sur B : {f2(rec('multi_brut', 'B'))} | 2 |")

    # D par les poids hors embeddings
    L.append(f"| D | norme brute de K (jauge gain ↔ projection) | famille « λ seul varie » (A) ; échoue sur B et C | A / B / C : {trois('multi_brut')} | 1, 2 |")
    L.append(f"| D | même estimateur après une reparamétrisation exacte (γ × 2), perte inchangée | grille | déplacement médian "
             f"{f2(e2['A']['attaque']['estimateurs']['brut']['multi']['gains_x2']['mediane_abs'])} doublement, à coût nul | 2 (partie A) |")
    L.append(f"| D | kurtosis de la matrice de sortie et α de Hill de la seconde matrice du MLP, repliées (fonction) | A, B, C, ρ dans l'intervalle d'étalonnage | "
             f"A / B / C : {trois('multi_replie')} ; survie conjointe p = {f2(e2['explo']['p_survie']['multi_replie']['trois'])} ; "
             f"{f2(A['replie']['est']['multi']['par_rotation']['r4'])} en extrapolation (ρ = 4) ; tient à une paire (R1) | 2 |")
    L.append(f"| D | inversion de la perte d'évaluation (référence, P3) | A, B, C ; même données et architecture que l'étalonnage | A / B / C : {trois('perte')} | 2 |")

    # embeddings : étape 3. Lignes construites ici à partir des valeurs (deviations.md, E40) : la borne du modèle de tirage
    # (détection exacte, qui lit le journal d'entraînement et pas les poids) est séparée de la lecture sur les poids.
    rv = lire_revue()
    if e3a and e3:
        c, cb = e3a["comptage"], e3["comptage"]
        def med(e, R):
            x = c[e][R] if R in ("grille", "A", "B", "C") else cb[e][R]
            return f2(x["mediane"]).replace("inf", "∞")
        tous = ("grille", "A", "B", "C", "E", "F", "G")
        L.append(f"| D (borne) | modèle de tirage : nombre exact de tokens jamais vus, lu dans le journal d'entraînement (détection exacte : n'utilise pas les poids) | "
                 f"{', '.join(tous)} | médiane, exact sur l'entraînement : {' / '.join(med('exact:train:oracle', R) for R in tous)} ; "
                 f"fenêtres de référence : {' / '.join(med('fenetres:ref:oracle', R) for R in tous)} ; vaut jusqu'à D_sat ≈ {f2(e3a['grand_D']['jetons:ref']['D_sat'], '.1e')} tokens (revue, R2 et R4) | 3 |")
        L.append(f"| D | même comptage, lecture sur les poids seuls (détection \\|s\\| < 0,15, fréquences de référence) | non liés, weight decay sur les embeddings (88 modèles) | "
                 f"jetons : {' / '.join(f'{R} ' + med('jetons:ref', R) for R in ('grille', 'A', 'B', 'C'))} | 3 (partie A) |")
        L.append(f"| D | même lecture sur les poids seuls (fenêtres, référence) | E / F / G | {' / '.join(med('fenetres:ref', R) for R in ('E', 'F', 'G'))} ; F − E : "
                 f"{f2(e3['diff_F_moins_E']['fenetres:ref']['moyenne'], '+.2f')} doublement. Détection : "
                 + (f"{' et '.join(f2(rv['resume_comptage'][R]['detectes_sur_jamais_vus'], '.1f') for R in ('E', 'F'))} lignes détectées par ligne jamais vue sur E et F, " if rv else "")
                 + "en partie par principe (token vu quand ηₜ ≈ 0 ; revue, R2) | 3 |")
        fr, st = e3["front"], "0.25"
        r1 = (f" ; â / b̂ = {f2(rv['regression_front']['k=a/b'])} [{f2(rv['regression_front']['k_ic95'][0])} ; {f2(rv['regression_front']['k_ic95'][1])}] : "
              f"la position du front suit D·η² (revue, R1, exploratoire)") if rv else ""
        L.append(f"| D·η² | position du front de maturation, sans weight decay sur les embeddings | E, F | â = {f2(fr[st]['a'])} [{f2(fr[st]['ic_a'][0])} ; {f2(fr[st]['ic_a'][1])}], "
                 f"b̂ = {f2(fr[st]['b'])} : classé {fr[st]['classe']} par la règle préenregistrée (pente en log D ≠ 1){r1} | 3 |")
        fe = e3["front_est"]
        L.append(f"| D | front étalonné sur E, appliqué à F (η différent) | F | {f2(fe['front']['F']['mediane'])} ; corrigé par η (f·D·η) : {f2(fe['front_eta']['F']['mediane'])}"
                 + (f" ; corrigé en D·η² (η connu ; revue, R1, exploratoire) : {f2(rv['front_eta2_sur_F']['mediane'])}" if rv else "") + " | 3 |")
        G = e3["G"]
        L.append(f"| — | embeddings liés : plancher, détection, comptage | G | écart au plancher ≥ {f2(100 * G['ecart_plancher'][0], '.0f')} % ; AUC de −\\|s\\| au plus {f2(G['auc_norme_max'], '.3f')} "
                 f"(\\|s\\| classe les tokens jamais vus à l'envers de la règle préenregistrée), Magikarp {f2(G['auc_magikarp_max'], '.4f')} ; comptage par la règle \\|s\\| < 0,15 : échoue | 3 |")
    else:
        L.append("| D, f·D ou f·D·η | front de maturation, comptage sans weight decay sur les embeddings, embeddings liés | E, F, G | étape 3, partie B : à venir | 3 |")

    # étape 4 : lignes produites par scripts/analyser_etape4.py à partir de ses valeurs
    e4 = lire("etape-4-valeurs.json")
    if e4:
        L += e4["lignes_carte"]

    # étape 5 : lignes produites par scripts/analyser_etape5.py (une par partie, avec son erreur et sa portée)
    e5 = lire("etape-5-valeurs.json")
    if e5:
        L += e5["lignes_carte"]

    # étape 6 : lignes produites par scripts/analyser_etape6.py
    e6 = lire("etape-6-valeurs.json")
    if e6 and e6.get("lignes_carte"):
        L += e6["lignes_carte"]
    else:
        e6 = None

    L += ["", "Ce que la carte ne couvre pas : "
          + ("pour les entraînements contrôlés, " if e5 else "")
          + ("deux largeurs (d = 256 et 512) d'une même profondeur, deux échelles d'initialisation et un seul jeu de données ; " if e6
             else "une seule taille de modèle et un seul jeu de données ; ")
          + ("deux formes de courbe (cosinus, palier puis chute) ; " if e4 else "une seule forme de courbe de taux ; ")
          + ("trois lots (8, 16 et 32 × 256), tous petits devant ceux des modèles publics ; " if e6 else "deux lots (16 × 256 et 8 × 256) ; " if e5 else "")
          + "ρ entre 0,25 et 4 ; la perte de comparaison est toujours étalonnée sur les mêmes données et la même architecture."
          + (" Modèles publics : le plancher sur deux familles et deux codes (Pythia, trois tailles ; OLMo 7B April 2024) ; le front sur une seule "
             "trajectoire (OLMo 2 1B, début d'entraînement), où il n'est pas testable." if e6 else
             " Modèles publics : le plancher sur une seule famille (Pythia, trois tailles) ; le front sur une seule trajectoire (OLMo 2 1B, "
             "début d'entraînement), où il n'est pas testable." if e5 else "")]
    (RACINE / "carte.md").write_text("\n".join(L) + "\n")
    print("carte.md écrite :", len(L), "lignes")


if __name__ == "__main__":
    main()
