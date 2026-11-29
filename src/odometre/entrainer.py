"""Entraînement d'un modèle fini : un budget, une graine, une courbe de taux complète.

Usage :
    uv run python -m odometre.entrainer --config configs/etape0.yaml --nom b01_s0 --facteur 1 --graine 0

Sorties dans <racine>/<nom>/ :
    config.json        configuration complète, versions, commit git
    taux.npy           taux d'apprentissage appliqué à chaque pas (float64)
    perte_train.npy    perte de chaque pas
    norme_grad.npy     norme du gradient avant écrêtage, à chaque pas
    expositions.npz    comptes exacts par token (entrée, cible, pas présents, premier, dernier)
    normes_init.npy    norme initiale de chaque ligne d'embedding d'entrée
    eval.npy           perte moyenne par fenêtre du jeu d'évaluation
    poids_final.pt     poids finaux (float32)
    resultat.json      D, ρ, ln Π(1−ηλ), perte d'évaluation, durée
    journal.log        journal texte
Reprise : relancer la même commande. checkpoint.pt est supprimé à la fin.

Accumulation (étape 6, deviations.md, E57) : `budget.micro_lots` = k > 1 découpe le lot de chaque pas en k micro-lots de
lot / k séquences, dont les gradients (pertes divisées par k) s'additionnent avant l'écrêtage et le pas d'AdamW : même
mise à jour qu'un lot entier, à l'arrondi flottant près, sans le garder en mémoire. Clé absente : k = 1, et le pas est
exactement celui du code antérieur.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from . import courbe, optim
from .donnees import Expositions, Fenetres, ordre_passage_unique
from .modele import ConfigModele, Decodeur


def commit_git() -> str:
    try:
        racine = Path(__file__).resolve().parent
        h = subprocess.run(["git", "rev-parse", "HEAD"], cwd=racine, capture_output=True, text=True).stdout.strip()
        sale = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=racine,
                              capture_output=True, text=True).stdout.strip()
        return h + ("+modifs" if sale else "")
    except Exception:
        return "inconnu"


def sauver_atomique(objet, chemin: Path) -> None:
    tmp = chemin.with_suffix(chemin.suffix + ".tmp")
    torch.save(objet, tmp)
    os.replace(tmp, chemin)


@torch.no_grad()
def evaluer(modele: Decodeur, fen: Fenetres, n: int, lot: int, appareil: torch.device) -> np.ndarray:
    """Perte moyenne par fenêtre sur les n premières fenêtres du jeu d'évaluation."""
    modele.eval()
    n = min(n, fen.n)
    pertes = []
    for i in range(0, n, lot):
        x, y = fen.lot(np.arange(i, min(i + lot, n)))
        x, y = torch.from_numpy(x).to(appareil), torch.from_numpy(y).to(appareil)
        p = modele(x, y, reduction="none").view(x.shape).mean(dim=1)
        pertes.append(p.float().cpu().numpy().astype(np.float64))  # MPS n'a pas de float64
    modele.train()
    return np.concatenate(pertes)


def entrainer(cfg: dict, nom: str, facteur: int, graine: int, racine: str | Path,
              arret_apres: int | None = None, journal_stdout: bool = False) -> dict | None:
    """Entraîne un modèle jusqu'au bout. `arret_apres` (tests) : s'arrêter après ce pas en laissant un checkpoint."""
    dossier = Path(racine) / nom
    dossier.mkdir(parents=True, exist_ok=True)
    f_res = dossier / "resultat.json"
    if f_res.exists():
        return json.loads(f_res.read_text())

    cm, co, cd, cb, cv = cfg["modele"], cfg["optim"], cfg["donnees"], cfg["budget"], cfg.get("divers", {})
    appareil = torch.device(cv.get("appareil", "mps"))
    lot, ctx = cb["lot"], cm["ctx"]
    micro = cb.get("micro_lots", 1)   # étape 6 : accumulation de gradients ; absent des recettes antérieures, donc 1
    if micro < 1 or lot % micro:
        raise ValueError(f"micro_lots invalide : {micro} pour un lot de {lot}")
    taille_micro = lot // micro
    pas = cb["pas_unite"] * facteur
    chauffe = max(1, round(co["frac_chauffe"] * pas))
    lam, eta_pic = co["lam"], co["eta_pic"]
    forme = co.get("forme", "cosinus")   # étape 4 : « palier » ; absente des recettes antérieures, donc cosinus
    fin = courbe.fin_palier(pas, co["frac_palier"]) if forme == "palier" else None
    wd = {"emb": co["wd_emb"], "pos": co["wd_pos"], "sortie": co["wd_sortie"],
          "gains": co["wd_gains"], "matrices": True}

    def log(msg: str) -> None:
        ligne = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        with open(dossier / "journal.log", "a") as f:
            f.write(ligne + "\n")
        if journal_stdout:
            print(f"[{nom}] {ligne}", flush=True)

    fen = Fenetres(cd["train"], ctx)
    ordre = ordre_passage_unique(fen.n, pas, lot, graine)

    torch.manual_seed(graine)
    modele = Decodeur(ConfigModele(**cm))  # initialisation sur CPU : reproductible d'une machine à l'autre
    normes_init = modele.emb.weight.detach().norm(dim=1).double().numpy().copy()
    modele.to(appareil)
    opt = optim.construire(modele, eta_pic, lam, co["beta1"], co["beta2"], co["eps"], wd)

    expo = Expositions(cm["vocab"])
    taux_log = np.zeros(pas, dtype=np.float64)
    perte_log = np.full(pas, np.nan, dtype=np.float32)
    grad_log = np.full(pas, np.nan, dtype=np.float32)
    debut, duree_avant = 0, 0.0

    f_ckpt = dossier / "checkpoint.pt"
    if f_ckpt.exists():
        ck = torch.load(f_ckpt, map_location="cpu", weights_only=False)
        assert ck["pas_total"] == pas and ck["graine"] == graine
        modele.load_state_dict(ck["modele"])
        opt.load_state_dict(ck["opt"])
        expo.charger(ck["expositions"])
        debut, duree_avant = ck["pas"], ck["duree"]
        taux_log[:debut], perte_log[:debut], grad_log[:debut] = ck["taux"], ck["perte"], ck["grad"]
        log(f"reprise au pas {debut}/{pas}")
    else:
        config_complete = {
            "nom": nom, "facteur": facteur, "graine": graine, "pas": pas, "chauffe": chauffe,
            "tokens_D": pas * lot * ctx, "cfg": cfg, "parametres": modele.n_parametres(),
            "torch": torch.__version__, "numpy": np.__version__, "python": platform.python_version(),
            "machine": platform.platform(), "appareil": str(appareil), "commit": commit_git(),
        }
        (dossier / "config.json").write_text(json.dumps(config_complete, indent=2, ensure_ascii=False))
        np.save(dossier / "normes_init.npy", normes_init)
        log(f"début : {pas} pas, lot {lot}" + (f" ({micro} micro-lots de {taille_micro})" if micro > 1 else "") + f", ctx {ctx}, D = {pas * lot * ctx} tokens, "
            f"eta_pic {eta_pic}, lambda {lam}, {modele.n_parametres()} paramètres, {appareil}")

    def checkpoint(t_suivant: int, duree: float) -> None:
        sauver_atomique({
            "modele": {k: v.cpu() for k, v in modele.state_dict().items()}, "opt": opt.state_dict(),
            "pas": t_suivant, "pas_total": pas, "graine": graine, "duree": duree,
            "expositions": expo.etat(), "taux": taux_log[:t_suivant].copy(),
            "perte": perte_log[:t_suivant].copy(), "grad": grad_log[:t_suivant].copy(),
        }, f_ckpt)

    journal_pas = cv.get("journal_pas", 100)
    ckpt_s = 60.0 * cv.get("ckpt_minutes", 10)
    pause = cv.get("pause_s", 0.0)
    t0 = time.perf_counter()
    dernier_ckpt = t0
    tampon_perte, tampon_grad, tampon_debut = [], [], debut

    def vider(t_fin: int) -> None:
        nonlocal tampon_perte, tampon_grad, tampon_debut
        if tampon_perte:
            perte_log[tampon_debut:t_fin] = torch.stack(tampon_perte).float().cpu().numpy()
            grad_log[tampon_debut:t_fin] = torch.stack(tampon_grad).float().cpu().numpy()
        tampon_perte, tampon_grad, tampon_debut = [], [], t_fin

    modele.train()
    for t in range(debut, pas):
        lr = courbe.taux(t, pas, chauffe, eta_pic, forme, fin)
        for g in opt.param_groups:
            g["lr"] = lr
        taux_log[t] = lr
        x, y = fen.lot(ordre[t])
        expo.ajouter(t, x, y)
        if micro == 1:
            xb, yb = torch.from_numpy(x).to(appareil), torch.from_numpy(y).to(appareil)
            perte = modele(xb, yb)
            opt.zero_grad(set_to_none=False)  # gradients à zéro, jamais None : le decay s'applique à tout
            perte.backward()
        else:
            opt.zero_grad(set_to_none=False)
            perte = None
            for k in range(micro):   # micro-lots dans l'ordre des fenêtres du lot (triées par Fenetres.lot)
                sl = slice(k * taille_micro, (k + 1) * taille_micro)
                xb, yb = torch.from_numpy(x[sl]).to(appareil), torch.from_numpy(y[sl]).to(appareil)
                pk = modele(xb, yb) / micro   # moyenne sur le lot entier : micro-lots de même taille
                pk.backward()
                perte = pk.detach() if perte is None else perte + pk.detach()
        norme = torch.nn.utils.clip_grad_norm_(modele.parameters(), co["clip"])
        opt.step()
        tampon_perte.append(perte.detach())
        tampon_grad.append(norme.detach())
        if pause:
            time.sleep(pause)

        fait = t + 1
        if fait % journal_pas == 0 or fait == pas or fait == arret_apres:
            vider(fait)
            if not np.all(np.isfinite(perte_log[max(debut, fait - journal_pas):fait])):
                log(f"ERREUR : perte non finie avant le pas {fait}")
                (dossier / "ECHEC").write_text(f"perte non finie avant le pas {fait}\n")
                return None
            ecoule = time.perf_counter() - t0
            debit = (fait - debut) * lot * ctx / ecoule
            log(f"pas {fait}/{pas} taux {lr:.3e} perte {np.mean(perte_log[max(0, fait - journal_pas):fait]):.4f} "
                f"{debit:.0f} tok/s reste {(pas - fait) * lot * ctx / debit / 60:.1f} min")
        if arret_apres is not None and fait == arret_apres:
            checkpoint(fait, duree_avant + time.perf_counter() - t0)
            return None
        if time.perf_counter() - dernier_ckpt > ckpt_s and fait < pas:
            vider(fait)
            checkpoint(fait, duree_avant + time.perf_counter() - t0)
            dernier_ckpt = time.perf_counter()

    duree = duree_avant + time.perf_counter() - t0
    assert int(expo.entree.sum()) == pas * lot * ctx, "comptes d'exposition incohérents"

    fen_eval = Fenetres(cd["eval"], ctx)
    pertes_eval = evaluer(modele, fen_eval, cd["n_eval"], cv.get("lot_eval", lot), appareil)

    np.save(dossier / "taux.npy", taux_log)
    np.save(dossier / "perte_train.npy", perte_log)
    np.save(dossier / "norme_grad.npy", grad_log)
    np.savez_compressed(dossier / "expositions.npz", **expo.etat())
    np.save(dossier / "eval.npy", pertes_eval)
    sauver_atomique({k: v.cpu() for k, v in modele.state_dict().items()}, dossier / "poids_final.pt")

    res = {
        "nom": nom, "facteur": facteur, "graine": graine, "pas": pas, "lot": lot, "ctx": ctx,
        **({"micro_lots": micro} if micro > 1 else {}),
        "tokens_D": pas * lot * ctx, "eta_pic": eta_pic, "lam": lam, "chauffe": chauffe,
        "forme": forme, "fin_palier": fin,
        "rho": courbe.rho(taux_log, lam), "log_produit": courbe.log_produit(taux_log, lam),
        "somme_taux": float(taux_log.sum()),
        "perte_eval": float(pertes_eval.mean()),
        "perte_eval_erreur_type": float(pertes_eval.std(ddof=1) / math.sqrt(len(pertes_eval))),
        "n_eval_fenetres": int(len(pertes_eval)),
        "perte_train_finale": float(np.mean(perte_log[-min(100, pas):])),
        "tokens_jamais_vus": int((expo.entree == 0).sum()),
        "duree_s": duree, "tokens_par_s": pas * lot * ctx / duree if duree > 0 else None,
        "commit": commit_git(),
    }
    f_res.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    if f_ckpt.exists():
        f_ckpt.unlink()
    log(f"fin : perte d'évaluation {res['perte_eval']:.4f}, rho {res['rho']:.4f}, {duree / 60:.1f} min")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--nom", required=True)
    ap.add_argument("--facteur", type=int, required=True)
    ap.add_argument("--graine", type=int, required=True)
    ap.add_argument("--racine", default="runs")
    ap.add_argument("--lam", type=float, default=None, help="remplace optim.lam (runs de contrôle, pilotes)")
    ap.add_argument("--eta", type=float, default=None, help="remplace optim.eta_pic (pilotes)")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    if a.lam is not None:
        cfg["optim"]["lam"] = a.lam
    if a.eta is not None:
        cfg["optim"]["eta_pic"] = a.eta
    res = entrainer(cfg, a.nom, a.facteur, a.graine, a.racine, journal_stdout=True)
    sys.exit(0 if res is not None else 2)


if __name__ == "__main__":
    main()
