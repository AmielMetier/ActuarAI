import time
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import (
    GridSearchCV, GroupKFold, GroupShuffleSplit, KFold, cross_val_predict, train_test_split,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

MODEL_NAMES = ["KNN", "Ridge (Poly d=2)", "Random Forest", "HistGB", "MLP"]
MODE_LABELS = {"naif": "Normal (brut)", "actuariel": "Actuariel"}
CIBLES = ["prime_unique", "prime_annuelle", "reserve"]
N_MIN_TEST = 5  # en dessous, pas de jeu de test
N_MIN_CV = 6    # contrats d'entrainement necessaires pour la validation croisee


# --- Preparation des donnees ---

def annuite_certaine(n, i):
    # 1 euro en fin d'annee pendant n ans, sans mortalite
    return np.where(i == 0, n, (1 - (1 + i) ** (-n)) / np.where(i == 0, 1, i))


def ajouter_variables(df, avec_t=False):
    # variables financieres ajoutees en mode actuariel (elles n'utilisent pas TGF05)
    df = df.copy()
    i, n, m, m_prime = df["i"], df["n"], df["m"], df["m_prime"]
    df["v_mprime"] = (1 + i) ** (-m_prime)
    df["a_n_certain"] = annuite_certaine(n, i)

    if avec_t:
        t = df["t"]
        df["ratio_t"] = t / (m_prime + n)
        df["age_t"] = df["x"] + t
        df["differe_restant"] = np.maximum(0, m_prime - t)
        df["rentes_restantes"] = np.maximum(0, m_prime + n - np.maximum(m_prime, t))
        df["primes_restantes"] = np.maximum(0, m - t)

        # reserve sans mortalite pour 1 euro de rente
        # (les facteurs 1 + i des primes d'avance se simplifient)
        prime = df["v_mprime"] * df["a_n_certain"] / annuite_certaine(m, i)
        df["vap_rentes"] = (1 + i) ** (-df["differe_restant"]) * annuite_certaine(df["rentes_restantes"], i)
        df["vap_primes"] = prime * annuite_certaine(df["primes_restantes"], i)
        df["reserve_certaine"] = df["vap_rentes"] - df["vap_primes"]
    return df


def choisir_colonnes(cible, mode):
    colonnes = ["x", "m", "m_prime", "n", "i", "A", "gen"]
    if cible == "prime_unique":
        colonnes.remove("m")
    if cible == "reserve":
        colonnes.append("t")
    if mode == "naif":
        return colonnes

    colonnes.remove("A")  # la cible est deja divisee par A
    colonnes += ["v_mprime", "a_n_certain"]
    if cible == "reserve":
        colonnes += ["ratio_t", "age_t", "differe_restant", "rentes_restantes", "primes_restantes",
                     "vap_rentes", "vap_primes", "reserve_certaine"]
    return colonnes


def facteur_cible(df, cible, mode):
    # montant par lequel on divise la cible avant l'entrainement
    if mode == "naif":
        return np.ones(len(df))
    if cible == "reserve":
        return df["A"].to_numpy()

    # prime calculee sans mortalite : le modele apprend seulement l'effet de la mortalite
    i = df["i"]
    prime = df["A"] * (1 + i) ** (-df["m_prime"]) * annuite_certaine(df["n"], i)
    if cible == "prime_annuelle":
        prime = prime / (annuite_certaine(df["m"], i) * (1 + i))
    return prime.to_numpy()


def utilise_log(cible, mode):
    return mode == "actuariel" and cible != "reserve"


def vers_euros(pred, facteur, log):
    if log:
        pred = np.exp(np.clip(pred, -20, 8))  # borne pour eviter un depassement de l'exponentielle
    return pred * facteur


# --- Modeles ---

def creer_modeles(n_train):
    k = min(5, max(1, n_train - 1))
    feuille = max(1, min(5, n_train // 4))

    modeles = {
        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsRegressor(n_neighbors=k, weights="distance")),
        ]),
        "Ridge (Poly d=2)": Pipeline([
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0)),
        ]),
        "Random Forest": RandomForestRegressor(
            n_estimators=150, max_depth=12, min_samples_leaf=feuille, random_state=42),
        "HistGB": HistGradientBoostingRegressor(
            max_depth=4, learning_rate=0.08, max_iter=150, min_samples_leaf=feuille, random_state=42),
        # le reseau apprend mieux si la cible est centree et reduite
        "MLP": TransformedTargetRegressor(
            regressor=Pipeline([
                ("scaler", StandardScaler()),
                ("model", MLPRegressor(hidden_layer_sizes=(64, 32), alpha=0.01, max_iter=800, random_state=42)),
            ]),
            transformer=StandardScaler(),
        ),
    }
    reglages = {
        "KNN": f"k={k}, distance",
        "Ridge (Poly d=2)": "deg=2, alpha=1.0",
        "Random Forest": f"trees=150, depth=12, leaf={feuille}",
        "HistGB": f"depth=4, lr=0.08, iter=150, leaf={feuille}",
        "MLP": "layers=(64, 32), alpha=0.01",
    }
    return modeles, reglages


def creer_grilles(n_train):
    # reglages testes par validation croisee (5 paquets, donc 4/5 des donnees pour apprendre)
    voisins = [k for k in (3, 5, 7, 10) if k < n_train * 4 // 5]
    return {
        "KNN": {"model__n_neighbors": voisins, "model__weights": ["uniform", "distance"]},
        "Ridge (Poly d=2)": {"model__alpha": [0.1, 1.0, 10.0]},
        "Random Forest": {"max_depth": [8, 12, None], "min_samples_leaf": [1, 3]},
        "HistGB": {"max_depth": [3, 5], "learning_rate": [0.05, 0.1], "min_samples_leaf": [1, 5]},
        "MLP": {
            "regressor__model__hidden_layer_sizes": [(32,), (64, 32)],
            "regressor__model__alpha": [0.001, 0.01],
        },
    }


def texte_reglages(params):
    return ", ".join(f"{nom.split('__')[-1]}={val}" for nom, val in params.items())


# --- Scores ---

def calculer_r2(y, pred):
    return float(r2_score(y, pred)) if len(y) >= 2 else None


def calculer_scores(y, pred):
    non_nul = np.abs(y) > 1e-6  # l'erreur relative n'a pas de sens pour une reserve nulle
    erreurs = 100 * np.abs(pred[non_nul] - y[non_nul]) / np.abs(y[non_nul])
    return {
        "r2": calculer_r2(y, pred),
        "mae": float(mean_absolute_error(y, pred)),
        "median_ape": float(np.median(erreurs)) if len(erreurs) > 0 else None,
        "taux_sous_tarif": float(100 * np.mean(pred < y)),
    }


# --- Entrainement ---

def separer(df, cible):
    # 80 % des contrats pour l'entrainement, 20 % pour le test
    indices = np.arange(len(df))
    if df["contract_id"].nunique() < N_MIN_TEST:
        return indices, indices[:0]
    if cible == "reserve":
        # toutes les dates d'un contrat restent du meme cote
        decoupe = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        return next(decoupe.split(df, groups=df["contract_id"]))
    return train_test_split(indices, test_size=0.2, random_state=42)


def entrainer_une_cible(df, cible, mode, use_cv, progression):
    if mode == "actuariel":
        df = ajouter_variables(df, avec_t=(cible == "reserve"))
    colonnes = choisir_colonnes(cible, mode)
    log = utilise_log(cible, mode)

    train, test = separer(df, cible)
    X = df[colonnes].to_numpy(dtype=float)
    y = df[cible].to_numpy()
    facteur = facteur_cible(df, cible, mode)
    y_train = y[train] / facteur[train]
    if log:
        y_train = np.log(y_train)

    contrats_train = df["contract_id"].to_numpy()[train]
    faire_cv = use_cv and len(np.unique(contrats_train)) >= N_MIN_CV
    if cible == "reserve":
        cv, groupes = GroupKFold(n_splits=5), contrats_train
    else:
        cv, groupes = KFold(n_splits=5, shuffle=True, random_state=42), None

    modeles, reglages = creer_modeles(len(train))
    grilles = creer_grilles(len(train))
    metrics = {}
    for nom in MODEL_NAMES:
        if progression is not None:
            progression(cible, nom)
        debut = time.perf_counter()
        cv_r2 = None

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            if faire_cv:
                recherche = GridSearchCV(modeles[nom], grilles[nom], cv=cv, scoring="r2")
                recherche.fit(X[train], y_train, groups=groupes)
                modeles[nom] = recherche.best_estimator_
                reglages[nom] = texte_reglages(recherche.best_params_)
                # R2 de validation croisee recalcule en euros, comme le R2 test
                pred_cv = cross_val_predict(modeles[nom], X[train], y_train, cv=cv, groups=groupes)
                cv_r2 = calculer_r2(y[train], vers_euros(pred_cv, facteur[train], log))
            else:
                modeles[nom].fit(X[train], y_train)
        temps = time.perf_counter() - debut

        pred_train = vers_euros(modeles[nom].predict(X[train]), facteur[train], log)
        if len(test) > 0:
            scores = calculer_scores(y[test], vers_euros(modeles[nom].predict(X[test]), facteur[test], log))
        else:
            scores = {"r2": None, "mae": None, "median_ape": None, "taux_sous_tarif": None}
        metrics[nom] = {
            "params": reglages[nom],
            "r2_train": calculer_r2(y[train], pred_train),
            "cv_r2": cv_r2,
            "fit_time": temps,
            **scores,
        }
    return {"models": modeles, "metrics": metrics}


def entrainer_modeles(df_contrats, df_reserves, mode="actuariel", use_cv=False, progression=None):
    # progression(cible, modele) est appelee avant chaque entrainement, pour la barre de l'interface
    resultats = {}
    for cible in CIBLES:
        df = df_reserves if cible == "reserve" else df_contrats
        resultats[cible] = entrainer_une_cible(df, cible, mode, use_cv, progression)
    return {"mode": mode, "use_cv": use_cv, "n_contrats": len(df_contrats), "cibles": resultats}


# --- Predictions ---

def predire(bundle, cible, nom, df):
    mode = bundle["mode"]
    if mode == "actuariel":
        df = ajouter_variables(df, avec_t=(cible == "reserve"))
    X = df[choisir_colonnes(cible, mode)].to_numpy(dtype=float)
    pred = bundle["cibles"][cible]["models"][nom].predict(X)
    pred = vers_euros(pred, facteur_cible(df, cible, mode), utilise_log(cible, mode))
    if cible == "reserve":
        pred = np.where(df["t"] > df["m_prime"] + df["n"], 0.0, pred)  # contrat termine
    return pred


def predire_courbe_reserves(bundle, nom, x, m, n, i, A, m_prime, gen, ts):
    df = pd.DataFrame({"x": x, "m": m, "m_prime": m_prime, "n": n, "i": i, "A": A, "gen": gen, "t": ts})
    return predire(bundle, "reserve", nom, df)


def predire_contrat(bundle, x, m, n, i, A, m_prime, gen, t):
    df = pd.DataFrame({"x": x, "m": m, "m_prime": m_prime, "n": n, "i": i, "A": A, "gen": gen, "t": [t]})
    return {cible: {nom: float(predire(bundle, cible, nom, df)[0]) for nom in MODEL_NAMES} for cible in CIBLES}


def evaluer_sur_contrats(bundle, df_contrats, df_reserves):
    # scores sur des contrats que les modeles n'ont jamais vus (utilise par etude.py)
    resultats = {}
    for cible in CIBLES:
        df = df_reserves if cible == "reserve" else df_contrats
        resultats[cible] = {}
        for nom in MODEL_NAMES:
            pred = predire(bundle, cible, nom, df)
            resultats[cible][nom] = {**calculer_scores(df[cible].to_numpy(), pred), "y_pred": pred}
    return resultats
