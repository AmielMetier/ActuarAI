# Figures et chiffres du rapport. A lancer apres etude.py, depuis la racine du projet :
#   python rapport/figures_rapport.py
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, KFold, train_test_split

ICI = Path(__file__).resolve().parent
RACINE = ICI.parent
sys.path.insert(0, str(RACINE))

import ml_models as ml
from actuariat import M_PRIME_VALS, charger_tgf05, courbe_reserves, generer_dataset, get_lx
from style import COULEURS_MODELES

FIG = ICI / "figures"
ETUDE = RACINE / "etude_resultats"
BLEU, GRIS = "#1f6f8b", "#8a97a3"
TITRES = {"prime_unique": "Prime unique", "prime_annuelle": "Prime annuelle", "reserve": "Réserves"}
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e3e8ec", "axes.axisbelow": True, "legend.frameon": False,
})


def sauver(fig, nom):
    fig.tight_layout()
    fig.savefig(FIG / f"{nom}.pdf")
    plt.close(fig)


def survie(table):
    fig, ax = plt.subplots(figsize=(5.6, 3))
    ages = np.arange(50, 121)
    for gen, coul in [(1950, "#9cc6d3"), (1975, "#4a93ab"), (2005, "#17324a")]:
        ax.plot(ages, [get_lx(table, a, gen) / get_lx(table, 50, gen) for a in ages], color=coul, lw=2,
                label=f"Génération {gen}")
    ax.set(xlabel="Âge", ylabel="Probabilité de survie depuis 50 ans")
    ax.legend()
    sauver(fig, "survie")


def donnees(df):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7))
    for ax, cible in zip(axes, ["prime_unique", "prime_annuelle"]):
        ax.hist(df[cible], bins=np.logspace(0, 5, 21), color=BLEU, edgecolor="white")
        ax.set_xscale("log")
        ax.set(title=TITRES[cible], xlabel="Montant en euros", ylabel="Nombre de contrats")
    vc = df["m"].value_counts().sort_index()
    axes[2].bar(vc.index.astype(str), vc.values, color=BLEU, width=0.7)
    axes[2].set(title="Durée des primes m", xlabel="m", ylabel="Nombre de contrats")
    sauver(fig, "donnees")

    noms = ["$x$", "$m$", "$m'$", "$n$", "$i$", "$A$", "Génération"]
    cols = ["x", "m", "m_prime", "n", "i", "A", "gen"]
    corr = df[cols + ["prime_unique", "prime_annuelle"]].corr("spearman").loc[["prime_unique", "prime_annuelle"], cols]
    fig, ax = plt.subplots(figsize=(6.4, 1.7))
    ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(7), noms)
    ax.set_yticks(range(2), ["Prime unique", "Prime annuelle"])
    ax.grid(False)
    for l in range(2):
        for c in range(7):
            v = corr.iloc[l, c]
            ax.text(c, l, f"{v:.2f}".replace(".", ","), ha="center", va="center", color="white" if abs(v) > 0.6 else "black")
    sauver(fig, "correlations")
    print(corr.round(2).to_string())


def apprentissage():
    d = pd.read_csv(ETUDE / "learning_curves.csv")
    d = d[d["mode"] == "actuariel"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.1), sharey=True)
    for ax, cible in zip(axes, TITRES):
        for nom, coul in COULEURS_MODELES.items():
            s = d[(d["cible"] == cible) & (d["modele"] == nom)]
            ax.plot(s["N"], s["r2"], "-o", ms=3, lw=1.5, color=coul, label=nom)
        ax.set(title=TITRES[cible], xlabel="Nombre de contrats N", ylim=(0.55, 1.01))
    axes[0].set_ylabel("R² médian")
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5, fontsize=8)
    fig.savefig(FIG / "apprentissage.pdf")
    plt.close(fig)


def par_differe(table, ext, ext_r):
    # erreur mediane sur la prime annuelle selon m', modeles et formule sans mortalite
    y = ext["prime_annuelle"].to_numpy()
    lignes = []
    for s in range(5):
        c, r = generer_dataset(table, 200, seed=100 + s)
        ev = ml.evaluer_sur_contrats(ml.entrainer_modeles(c, r), ext, ext_r)
        for nom in ml.MODEL_NAMES:
            ape = 100 * np.abs(ev["prime_annuelle"][nom]["y_pred"] - y) / y
            lignes += [(nom, d, np.median(ape[ext["m_prime"] == d])) for d in M_PRIME_VALS]
    res = pd.DataFrame(lignes, columns=["modele", "differe", "err"]).groupby(["modele", "differe"])["err"].median().unstack()
    for cible in ("prime_unique", "prime_annuelle"):
        f, v = ml.facteur_cible(ext, cible, "actuariel"), ext[cible].to_numpy()
        print("sans mortalite", cible, "mediane", round(100 * np.median(np.abs(f - v) / v), 2), "R2", round(ml.calculer_r2(v, f), 3))
    ape = 100 * np.abs(ml.facteur_cible(ext, "prime_annuelle", "actuariel") - y) / y
    res.loc["Sans mortalité"] = [np.median(ape[ext["m_prime"] == d]) for d in M_PRIME_VALS]
    res.round(2).to_csv(FIG / "erreur_par_differe.csv")
    print(res.round(1).to_string())
    tracer_differe(res)


def tracer_differe(res):
    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    pos = range(len(M_PRIME_VALS))
    ax.plot(pos, res.loc["Sans mortalité"], "--", color="#333333", lw=1.5, label="Formule sans mortalité")
    for nom, coul in COULEURS_MODELES.items():
        ax.plot(pos, res.loc[nom], "-o", ms=4, lw=1.5, color=coul, label=nom)
    ax.set_yscale("log")
    ax.set_yticks([0.5, 1, 2, 5, 10, 20, 50, 100], ["0,5", "1", "2", "5", "10", "20", "50", "100"])
    ax.minorticks_off()
    ax.set_xticks(pos, M_PRIME_VALS)
    ax.set(xlabel="Différé m' (années)", ylabel="Erreur médiane (%)")
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5))
    sauver(fig, "erreur_differe")


def grille(table):
    # scores de la recherche sur grille (prime annuelle, graine 2026), sur la cible transformee
    c, _ = generer_dataset(table, 200, seed=2026)
    w = ml.ajouter_variables(c)
    X = w[ml.choisir_colonnes("prime_annuelle", "actuariel")].to_numpy(float)
    y = np.log(c["prime_annuelle"].to_numpy() / ml.facteur_cible(w, "prime_annuelle", "actuariel"))
    app, _ = train_test_split(np.arange(200), test_size=0.2, random_state=42)
    modeles, _ = ml.creer_modeles(len(app))
    grilles = ml.creer_grilles(len(app))
    lignes = []
    for nom in modeles:
        s = GridSearchCV(modeles[nom], grilles[nom], cv=KFold(5, shuffle=True, random_state=42), scoring="r2")
        r = s.fit(X[app], y[app]).cv_results_
        lignes += [(nom, ml.texte_reglages(p), a, b)
                   for p, a, b in zip(r["params"], r["mean_test_score"], r["std_test_score"])]
    pd.DataFrame(lignes, columns=["modele", "reglage", "r2", "ecart_type"]).round(3).to_csv(FIG / "grille.csv", index=False)


def exemples(table):
    c, r = generer_dataset(table, 200, seed=42)
    b = ml.entrainer_modeles(c, r)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    for ax, (titre, x, mp, gen) in zip(axes, [("40 ans, différé 10 ans", 40, 10, 1986), ("60 ans, différé 20 ans", 60, 20, 1966)]):
        a = dict(x=x, m=10, n=20, i=0.015, A=1000.0, m_prime=mp, gen=gen)
        ts, v = courbe_reserves(table, **a)
        ax.plot(ts, v, color="#1d2b36", lw=2.5, label="Actuariel")
        for nom in ("KNN", "HistGB", "MLP"):
            ax.plot(ts, ml.predire_courbe_reserves(b, nom, ts=ts, **a), "--", lw=1.4, color=COULEURS_MODELES[nom], label=nom)
        ax.set(title=titre, xlabel="Année t")
    axes[0].set_ylabel("Réserve en euros")
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=8)
    fig.savefig(FIG / "exemples.pdf")
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    table = charger_tgf05()
    survie(table)
    donnees(generer_dataset(table, 200, seed=42)[0])
    apprentissage()
    par_differe(table, *generer_dataset(table, 500, seed=9999))
    exemples(table)
    grille(table)
