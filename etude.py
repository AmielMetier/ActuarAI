from pathlib import Path
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score

from actuariat import (
    charger_tgf05,
    courbe_reserves,
    generer_dataset,
    get_lx,
    reserve,
)
from ml_models import (
    MODE_LABELS,
    MODEL_NAMES,
    _ajouter_features_actuarielles,
    entrainer_modeles,
    evaluer_sur_contrats,
    predire_courbe_reserves,
)

OUT_DIR = Path(__file__).resolve().parent / "etude_resultats"
SEEDS = [0, 1, 2, 3, 4]
SIZES_LC = [10, 20, 30, 50, 75, 100, 150, 200]
CIBLES = ["prime_unique", "prime_annuelle", "reserve"]
CIBLE_TITRES = {
    "prime_unique": "Prime unique",
    "prime_annuelle": "Prime annuelle",
    "reserve": "Reserves V(t)",
}


def etude_dataset(table):
    print("1/6 Etude du dataset (N=200) et courbe TGF05...")
    df_c, df_r = generer_dataset(table, N=200, seed=42)

    cols_stats = ["x", "m", "m_prime", "n", "i", "A", "gen", "prime_unique", "prime_annuelle"]
    stats = df_c[cols_stats].describe().T
    stats.to_csv(OUT_DIR / "dataset_stats.csv")

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    axes[0, 0].hist(df_c["prime_unique"], bins=25, color="#1f77b4", edgecolor="white")
    axes[0, 0].set_title("Distribution de la prime unique (EUR)")
    axes[0, 0].set_xlabel("EUR")

    axes[0, 1].hist(df_c["prime_annuelle"], bins=25, color="#2ca02c", edgecolor="white")
    axes[0, 1].set_title("Distribution de la prime annuelle (EUR)")
    axes[0, 1].set_xlabel("EUR")

    vc_m = df_c["m"].value_counts().sort_index()
    axes[1, 0].bar(vc_m.index.astype(str), vc_m.values, color="#ff7f0e")
    axes[1, 0].set_title("Frequence de m (sous contrainte m <= m' + n)")
    axes[1, 0].set_xlabel("Duree des primes m")
    axes[1, 0].set_ylabel("Nombre de contrats")

    corr = df_c[cols_stats].corr()
    im = axes[1, 1].imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    axes[1, 1].set_xticks(range(len(cols_stats)))
    axes[1, 1].set_yticks(range(len(cols_stats)))
    axes[1, 1].set_xticklabels(cols_stats, rotation=45, ha="right", fontsize=8)
    axes[1, 1].set_yticklabels(cols_stats, fontsize=8)
    axes[1, 1].set_title("Matrice de correlation")
    fig.colorbar(im, ax=axes[1, 1], fraction=0.046)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_dataset_distributions.png", dpi=150)
    plt.close(fig)

    # Courbes de survie TGF05 depuis age 50 pour 3 generations
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ages = np.arange(50, 121)
    for gen, col in [(1950, "#1f77b4"), (1975, "#ff7f0e"), (2005, "#2ca02c")]:
        l50 = get_lx(table, 50, gen)
        survie = [get_lx(table, a, gen) / l50 for a in ages]
        ax.plot(ages, survie, linewidth=2.0, label=f"Generation {gen}", color=col)
    ax.set_title("Probabilite de survie TGF05 a partir de 50 ans")
    ax.set_xlabel("Age")
    ax.set_ylabel("t_p_50")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_tgf05_survie.png", dpi=150)
    plt.close(fig)
    return df_c, df_r


def comparer_modes(table, df_c_ext, df_r_ext):
    print("2/6 Comparaison Normal (brut) vs Actuariel (N=100 et N=200, 5 seeds)...")
    rows = []
    for N in (100, 200):
        for seed in SEEDS:
            df_c, df_r = generer_dataset(table, N=N, seed=100 + seed)
            for mode in ("naif", "actuariel"):
                bundle = entrainer_modeles(df_c, df_r, mode=mode, use_cv=False)
                evals = evaluer_sur_contrats(bundle, df_c_ext, df_r_ext)
                for cible in CIBLES:
                    for name in MODEL_NAMES:
                        m = evals[cible][name]
                        rows.append({
                            "N": N,
                            "seed": seed,
                            "mode": mode,
                            "cible": cible,
                            "modele": name,
                            "r2": m["r2"],
                            "mae": m["mae"],
                            "median_ape": m["median_ape"],
                            "taux_sous_tarif": m["taux_sous_tarif"],
                        })

    df_res = pd.DataFrame(rows)
    summary = (
        df_res.groupby(["N", "mode", "cible", "modele"])[["r2", "mae", "median_ape", "taux_sous_tarif"]]
        .median()
        .reset_index()
    )
    summary.to_csv(OUT_DIR / "comparaison_naif_actuariel.csv", index=False)

    # Figure comparative pour N=200
    sub = summary[summary["N"] == 200]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)
    y_pos = np.arange(len(MODEL_NAMES))
    bar_h = 0.36
    for ax, cible in zip(axes, CIBLES):
        s_naif = sub[(sub["cible"] == cible) & (sub["mode"] == "naif")].set_index("modele").reindex(MODEL_NAMES)
        s_act = sub[(sub["cible"] == cible) & (sub["mode"] == "actuariel")].set_index("modele").reindex(MODEL_NAMES)
        ax.barh(y_pos - bar_h / 2, s_naif["r2"], height=bar_h, label="Normal (brut)", color="#d62728", alpha=0.85)
        ax.barh(y_pos + bar_h / 2, s_act["r2"], height=bar_h, label="Actuariel", color="#1f77b4", alpha=0.9)
        ax.set_title(CIBLE_TITRES[cible])
        ax.set_xlabel("R2 median (test externe)")
        min_x = min(0.0, float(s_naif["r2"].min()) - 0.1)
        ax.set_xlim(min_x, 1.05)
        ax.axvline(0.0, color="gray", linewidth=0.8)
        ax.grid(True, axis="x", alpha=0.3)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(MODEL_NAMES)
    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle("Normal (brut) vs Actuariel - N=200, mediane sur 5 tirages (test: 500 contrats)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig3_naif_vs_actuariel.png", dpi=150)
    plt.close(fig)
    return summary


def etude_reference_sans_mortalite(table, df_c_ext, df_r_ext):
    print("3/6 Reference financiere sans mortalite vs ML (global vs age >= 80)...")
    df_c, df_r = generer_dataset(table, N=200, seed=42)
    work = _ajouter_features_actuarielles(df_r_ext, avec_t=True)
    y_true = df_r_ext["reserve"].to_numpy(dtype=float)
    v_cert = (work["reserve_certaine"] * work["A"]).to_numpy(dtype=float)
    mask_80 = (work["age_t"].to_numpy(dtype=float) >= 80.0)

    rows = [{
        "mode": "sans_ml",
        "modele": "Reserve certaine (sans mortalite)",
        "r2_global": float(r2_score(y_true, v_cert)),
        "mae_global": float(mean_absolute_error(y_true, v_cert)),
        "r2_age_80_plus": float(r2_score(y_true[mask_80], v_cert[mask_80])),
        "mae_age_80_plus": float(mean_absolute_error(y_true[mask_80], v_cert[mask_80])),
    }]

    for mode in ("naif", "actuariel"):
        bundle = entrainer_modeles(df_c, df_r, mode=mode, use_cv=False)
        evals = evaluer_sur_contrats(bundle, df_c_ext, df_r_ext)
        for name in MODEL_NAMES:
            y_pred = evals["reserve"][name]["y_pred"]
            rows.append({
                "mode": MODE_LABELS[mode],
                "modele": name,
                "r2_global": float(r2_score(y_true, y_pred)),
                "mae_global": float(mean_absolute_error(y_true, y_pred)),
                "r2_age_80_plus": float(r2_score(y_true[mask_80], y_pred[mask_80])),
                "mae_age_80_plus": float(mean_absolute_error(y_true[mask_80], y_pred[mask_80])),
            })

    df_ref = pd.DataFrame(rows)
    df_ref.to_csv(OUT_DIR / "reference_sans_mortalite.csv", index=False)
    return df_ref


def etude_cv(table, df_c_ext, df_r_ext):
    print("4/6 Validation croisee et tuning (N=200, Normal et Actuariel)...")
    df_c, df_r = generer_dataset(table, N=200, seed=2026)
    rows = []
    bundles = {}

    for mode in ("naif", "actuariel"):
        bundle = entrainer_modeles(df_c, df_r, mode=mode, use_cv=True)
        evals = evaluer_sur_contrats(bundle, df_c_ext, df_r_ext)
        bundles[mode] = (bundle, evals)
        for cible in CIBLES:
            for name in MODEL_NAMES:
                m_cv = bundle["cibles"][cible]["metrics"][name]
                m_ext = evals[cible][name]
                rows.append({
                    "mode": mode,
                    "cible": cible,
                    "modele": name,
                    "params": m_cv["params"],
                    "cv_r2": m_cv["cv_r2"],
                    "ext_r2": m_ext["r2"],
                    "ext_mae": m_ext["mae"],
                    "ext_median_ape": m_ext["median_ape"],
                    "ext_sous_tarif": m_ext["taux_sous_tarif"],
                    "fit_time": m_cv["fit_time"],
                })

    df_cv = pd.DataFrame(rows)
    df_cv.to_csv(OUT_DIR / "resultats_cv.csv", index=False)

    # Nuage predit vs exact (HistGB, les 2 modes)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for ax, (cible, df_src) in zip(axes, [
        ("prime_unique", df_c_ext),
        ("prime_annuelle", df_c_ext),
        ("reserve", df_r_ext),
    ]):
        y_true = df_src[cible].to_numpy(dtype=float)
        p_naif = bundles["naif"][1][cible]["HistGB"]["y_pred"]
        p_act = bundles["actuariel"][1][cible]["HistGB"]["y_pred"]
        ax.scatter(y_true, p_naif, s=10, alpha=0.35, color="#d62728", label="Normal (brut)")
        ax.scatter(y_true, p_act, s=10, alpha=0.35, color="#1f77b4", label="Actuariel")
        lim = max(float(y_true.max()), float(p_act.max()))
        ax.plot([0, lim], [0, lim], "k--", linewidth=1.0)
        ax.set_title(CIBLE_TITRES[cible])
        ax.set_xlabel("Exact TGF05 (EUR)")
        ax.set_ylabel("Predit HistGB (EUR)")
        ax.grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Predictions HistGB (optimise par CV, N=200) vs Exact TGF05 (500 contrats externes)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_pred_vs_exact.png", dpi=150)
    plt.close(fig)
    return df_cv


def etude_learning_curves(table, df_c_ext, df_r_ext):
    print("5/6 Courbes d'apprentissage (N=10..200, 5 seeds, Normal et Actuariel)...")
    rows = []
    for N in SIZES_LC:
        for seed in SEEDS:
            df_c, df_r = generer_dataset(table, N=N, seed=300 + seed)
            for mode in ("naif", "actuariel"):
                bundle = entrainer_modeles(df_c, df_r, mode=mode, use_cv=False)
                evals = evaluer_sur_contrats(bundle, df_c_ext, df_r_ext)
                for cible in CIBLES:
                    for name in MODEL_NAMES:
                        rows.append({
                            "N": N,
                            "seed": seed,
                            "mode": mode,
                            "cible": cible,
                            "modele": name,
                            "r2": evals[cible][name]["r2"],
                        })

    df_lc = pd.DataFrame(rows)
    summary = df_lc.groupby(["N", "mode", "cible", "modele"])["r2"].median().reset_index()
    summary.to_csv(OUT_DIR / "learning_curves.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)
    couleurs = {
        "KNN": "#1f77b4",
        "Ridge (Poly d=2)": "#ff7f0e",
        "Random Forest": "#9467bd",
        "HistGB": "#2ca02c",
        "MLP": "#d62728",
    }
    for ax, cible in zip(axes, CIBLES):
        for name in ("KNN", "Ridge (Poly d=2)", "HistGB", "MLP"):
            s_act = summary[(summary["cible"] == cible) & (summary["mode"] == "actuariel") & (summary["modele"] == name)]
            s_naif = summary[(summary["cible"] == cible) & (summary["mode"] == "naif") & (summary["modele"] == name)]
            ax.plot(s_act["N"], s_act["r2"], "-o", markersize=4, color=couleurs[name], label=f"{name} (Act.)")
            ax.plot(s_naif["N"], s_naif["r2"], "--", linewidth=1.2, alpha=0.65, color=couleurs[name], label=f"{name} (Norm.)")
        ax.set_title(CIBLE_TITRES[cible])
        ax.set_xlabel("Taille du dataset N")
        ax.set_ylim(-0.2, 1.05)
        ax.axhline(0.0, color="gray", linewidth=0.7)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("R2 median (test externe)")
    axes[0].legend(fontsize=7, loc="lower right", ncol=2)
    fig.suptitle("Courbes d'apprentissage (Actuariel trait plein vs Normal pointilles, 5 seeds)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig5_learning_curves.png", dpi=150)
    plt.close(fig)
    return summary


def etude_courbes_reserves(table):
    print("6/6 Exemples de trajectoires de reserves V(t)...")
    df_c, df_r = generer_dataset(table, N=200, seed=42)
    b_naif = entrainer_modeles(df_c, df_r, mode="naif", use_cv=False)
    b_act = entrainer_modeles(df_c, df_r, mode="actuariel", use_cv=False)

    cas = [
        ("Contrat standard (x=40, m=10, m'=10, n=20, i=1.5%)", 40, 10, 10, 20, 0.015, 1000.0, 1986),
        ("Contrat age (x=60, m=10, m'=20, n=20, i=1.5%)", 60, 10, 20, 20, 0.015, 1000.0, 1966),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for ax, (titre, x, m, mp, n, i, A, gen) in zip(axes, cas):
        ts, vs_exact = courbe_reserves(table, x, m, n, i, A, mp, gen)
        df_t = pd.DataFrame({
            "x": [x] * len(ts), "m": [m] * len(ts), "m_prime": [mp] * len(ts),
            "n": [n] * len(ts), "i": [i] * len(ts), "A": [A] * len(ts),
            "gen": [gen] * len(ts), "t": ts,
        })
        vs_cert = (_ajouter_features_actuarielles(df_t, avec_t=True)["reserve_certaine"] * A).to_numpy(float)
        vs_naif = predire_courbe_reserves(b_naif, "HistGB", x, m, n, i, A, mp, gen, ts)
        vs_act = predire_courbe_reserves(b_act, "HistGB", x, m, n, i, A, mp, gen, ts)

        ax.plot(ts, vs_exact, color="black", linewidth=2.2, label="Actuariel exact (TGF05)")
        ax.plot(ts, vs_cert, color="gray", linestyle=":", linewidth=1.6, label="Sans mortalite")
        ax.plot(ts, vs_naif, color="#d62728", linestyle="--", linewidth=1.6, label="HistGB Normal (brut)")
        ax.plot(ts, vs_act, color="#1f77b4", linestyle="-.", linewidth=1.8, label="HistGB Actuariel")
        ax.set_title(titre)
        ax.set_xlabel("Annee t")
        ax.set_ylabel("Reserve V(t) (EUR)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig6_courbe_reserves.png", dpi=150)
    plt.close(fig)


def main():
    t_start = time.perf_counter()
    OUT_DIR.mkdir(exist_ok=True)
    table = charger_tgf05()
    df_c_ext, df_r_ext = generer_dataset(table, N=500, seed=9999)

    etude_dataset(table)
    comp = comparer_modes(table, df_c_ext, df_r_ext)
    ref = etude_reference_sans_mortalite(table, df_c_ext, df_r_ext)
    df_cv = etude_cv(table, df_c_ext, df_r_ext)
    etude_learning_curves(table, df_c_ext, df_r_ext)
    etude_courbes_reserves(table)

    print("\n=== Resume Normal vs Actuariel (N=200, R2 median) ===")
    piv = comp[comp["N"] == 200].pivot(index=["cible", "modele"], columns="mode", values="r2")
    print(piv.round(4).to_string())

    print("\n=== Resume Reference sans mortalite (Reserves) ===")
    print(ref.round(4).to_string(index=False))

    print("\n=== Resume CV (N=200, test externe 500 contrats) ===")
    print(df_cv[["mode", "cible", "modele", "cv_r2", "ext_r2", "ext_median_ape"]].round(4).to_string(index=False))
    print(f"\nEtude terminee en {time.perf_counter() - t_start:.1f}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
