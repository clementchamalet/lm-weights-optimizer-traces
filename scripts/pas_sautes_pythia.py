"""D'où vient l'erreur du plancher sur Pythia : les pas sautés du loss scaling dynamique en float16 (post hoc).

Pythia est entraîné en float16 avec loss scaling dynamique (models/*/pythia-*.yml : "loss_scale": 0,
"loss_scale_window": 1000, "hysteresis": 2). Quand le gradient déborde, DeeperSpeed saute le pas : ni pas de
l'optimiseur (donc ni weight decay), ni pas du planning (deepspeed/runtime/engine.py, _take_model_step : « if overflow:
self.skipped_steps += 1 else: ... self.lr_scheduler.step() ») ; le compteur d'itérations de gpt-neox avance quand même
(megatron/training.py, train : « iteration += 1 » après chaque train_step). Un checkpoint nommé t porte donc t − s pas,
et ρ̂ = ρ(t − s) ≈ ρ(t) − s·λ·η_t : l'écart est d'un seul signe et vaut s pas au taux courant. Avec une fenêtre de 1 000
pas et une hystérésis de 2, l'échelle est relevée au plus une fois par fenêtre et chaque relèvement coûte au plus deux
débordements avant d'être annulé : au plus 2 pas sautés par millier de pas en régime établi.

On calcule, pour chaque checkpoint (fichiers conformes), le nombre implicite de pas sautés s = (ρ − ρ̂)/(λ·η_t), à partir
de t ≥ 1 000 (avant, η_t est trop petit et s n'est que du bruit), et on vérifie : s ≥ −1 (un seul signe), taux s/t sous
2 par millier. Sortie : rapports/pas-sautes-pythia.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(RACINE / "scripts"), str(RACINE / "src")]
import etendre_pythia as EP  # noqa: E402

PE = RACINE / "rapports" / "pythia-etendu-valeurs.json"
SORTIE = RACINE / "rapports" / "pas-sautes-pythia.json"
T_MIN, TAUX_MAX_REGLE = 1000, 2.0


def main() -> None:
    pe = json.loads(PE.read_text())
    par_modele = {}
    for m, v in pe["modeles"].items():
        lr = EP.LR[EP.taille(m)]
        taux = EP.C5.taux_pythia(143001, lr, lr / 10)
        s = {}
        for f in v["fichiers"]:
            t = f["pas"]
            if f.get("modele_final") or t < T_MIN:
                continue
            s.setdefault(t, []).append((f["rho_pub"] - f["rho_hat"]) / (EP.LAMBDA * taux[t - 1]))
        ts = sorted(s)
        sm = [float(np.mean(s[t])) for t in ts]
        rel = [(f["rho_hat"] - f["rho_pub"]) / f["rho_pub"] for f in v["fichiers"]
               if not f.get("modele_final") and f["rho_pub"] >= pe["seuil_rho_relatif"]]   # mêmes fichiers que VPyExtRel
        par_modele[m] = {"s_min": min(sm), "taux_max_par_mille": max(1000 * x / t for x, t in zip(sm, ts) if t >= 4000),
                         "s_fin": sm[-1], "rel_positif_max": max(rel), "rel_min": min(rel),
                         "s_au_pas_2000": float(np.mean(s[2000])) if 2000 in s else None}
    autres = {m: r for m, r in par_modele.items() if m != "pythia-1b"}
    rel_max = max((abs(r["rel_min"]), m) for m, r in par_modele.items())
    out = {"t_min": T_MIN, "taux_max_regle": TAUX_MAX_REGLE, "par_modele": par_modele,
           "resume": {"n_un_signe": sum(r["s_min"] >= -1 for r in par_modele.values()),
                      "taux_max_par_mille_hors_1b": max(r["taux_max_par_mille"] for r in autres.values()),
                      "s_min_hors_1b": min(r["s_min"] for r in autres.values()),
                      "rel_max": rel_max[0], "modele_rel_max": rel_max[1], "s_au_rel_max": par_modele[rel_max[1]]["s_au_pas_2000"],
                      "un_b_rel_positif_max": par_modele["pythia-1b"]["rel_positif_max"],
                      "un_b_s_min": par_modele["pythia-1b"]["s_min"]}}
    SORTIE.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(out["resume"], indent=1))


if __name__ == "__main__":
    main()
