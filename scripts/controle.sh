#!/bin/zsh
# Contrôle de l'étape 0 en cours : processus, avancement, anomalies, machine.
# Usage : zsh scripts/controle.sh
cd "$(dirname "$0")/.."
date
echo "--- lanceur"
if pgrep -f "lancer.py --plan configs/plan_etape0" >/dev/null; then echo "en cours"; else echo "ARRÊTÉ"; fi
echo "--- runs terminés"
uv run python - <<'PY'
import json, glob, time, os, yaml
plan = yaml.safe_load(open("configs/plan_etape0.yaml"))["runs"]
faits, unites = 0, 0
prevu = lambda pas: 0.25e-3 * (pas + 2)
for run in plan:
    f = f"runs/{run['nom']}/resultat.json"
    if not os.path.exists(f):
        continue
    r = json.load(open(f)); faits += 1; unites += r["facteur"]
    alerte = "" if run.get("lam") or abs(r["rho"] / (r["lam"] * r["eta_pic"] * (r["pas"] + 2) / 2) - 1) < 1e-9 else "  <-- RHO INATTENDU"
    print(f"{r['nom']:20s} pas {r['pas']:6d}  rho {r['rho']:.4f}  perte_eval {r['perte_eval']:.4f}  {r['tokens_par_s']:.0f} tok/s  {r['duree_s']/60:.1f} min{alerte}")
total = sum(x["facteur"] for x in plan)
duree = sum(json.load(open(f))["duree_s"] for f in glob.glob("runs/*/resultat.json"))
print(f"{faits}/{len(plan)} runs, {unites}/{total} unités, {duree/3600:.2f} h d'entraînement cumulé")
if unites:
    print(f"reste estimé : {(total-unites)*duree/unites/3600:.1f} h")
for d in glob.glob("runs/*/checkpoint.pt"):
    print(f"checkpoint {d} : vieux de {(time.time()-os.path.getmtime(d))/60:.0f} min")
PY
echo "--- run en cours"
tail -2 journaux/etape0.log
echo "--- anomalies"
setopt nonomatch; ls runs/*/ECHEC 2>/dev/null || echo "aucun fichier ECHEC"
echo "lignes d'erreur dans le journal : $(grep -ciE 'erreur|error|traceback|échec|nan' journaux/etape0.log)"
echo "--- machine"
pmset -g therm | head -3
pmset -g batt | sed -n 2p
df -h . | tail -1 | awk '{print "disque libre : "$4}'
du -sh runs | awk '{print "runs/ : "$1}'
memory_pressure | tail -1
