import time
import warnings
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import (
    GridSearchCV, GroupKFold, GroupShuffleSplit, KFold, cross_val_predict, train_test_split,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.neural_network import MLPRegressor

MODEL_NAMES = ["KNN", "Ridge (Poly d=2)", "Random Forest", "HistGB", "MLP"]
MODE_LABELS = {"naif": "Normal (brut)", "actuariel": "Actuariel"}
N_MIN_TEST = 5
N_MIN_CV = 6


def _annuite_certaine(n, i):
    # annuite certaine a terme echu sur n ans
    return np.where(i == 0.0, n, (1.0 - (1.0 + i) ** (-n)) / np.where(i == 0.0, 1.0, i))


def _ajouter_features_actuarielles(df, avec_t=False):
    out = df.copy()
    i_arr = out["i"].to_numpy(dtype=float)
    n_arr = out["n"].to_numpy(dtype=float)
    m_prime_arr = out["m_prime"].to_numpy(dtype=float)

    out["v_mprime"] = (1.0 + i_arr) ** (-m_prime_arr)
    out["a_n_certain"] = _annuite_certaine(n_arr, i_arr)
    if avec_t:
        duree = (out["m_prime"] + out["n"]).astype(float)
        out["ratio_t"] = out["t"].astype(float) / np.maximum(duree, 1.0)

        m_arr = out["m"].to_numpy(dtype=float)
        t_arr = out["t"].to_numpy(dtype=float)
        differe_restant = np.maximum(0.0, m_prime_arr - t_arr)
        rentes_restantes = np.maximum(0.0, m_prime_arr + n_arr - np.maximum(m_prime_arr, t_arr))
        primes_restantes = np.maximum(0.0, m_arr - t_arr)
        out["age_t"] = out["x"] + t_arr
        out["differe_restant"] = differe_restant
        out["rentes_restantes"] = rentes_restantes
        out["primes_restantes"] = primes_restantes

        # reserve financiere pour 1 euro de rente, sans mortalite
        # (les facteurs 1 + i des primes d'avance se simplifient)
        prime_fin_annee = out["v_mprime"] * out["a_n_certain"] / _annuite_certaine(m_arr, i_arr)
        out["vap_rentes"] = (1.0 + i_arr) ** (-differe_restant) * _annuite_certaine(rentes_restantes, i_arr)
        out["vap_primes"] = prime_fin_annee * _annuite_certaine(primes_restantes, i_arr)
        out["reserve_certaine"] = out["vap_rentes"] - out["vap_primes"]
    return out


def _get_feature_cols(cible, mode):
    if mode == "naif":
        if cible == "prime_unique":
            return ["x", "m_prime", "n", "i", "A", "gen"]
        if cible == "prime_annuelle":
            return ["x", "m", "m_prime", "n", "i", "A", "gen"]
        return ["x", "m", "m_prime", "n", "i", "A", "gen", "t"]

    if cible == "prime_unique":
        return ["x", "m_prime", "n", "i", "gen", "v_mprime", "a_n_certain"]
    if cible == "prime_annuelle":
        return ["x", "m", "m_prime", "n", "i", "gen", "v_mprime", "a_n_certain"]
    return [
        "x", "m", "m_prime", "n", "i", "gen", "t", "v_mprime", "a_n_certain", "ratio_t",
        "age_t", "differe_restant", "rentes_restantes", "primes_restantes",
        "vap_rentes", "vap_primes", "reserve_certaine",
    ]


def _utilise_log(cible, mode):
    # Passage au log sur les primes en mode actuariel (garantit des primes > 0)
    return mode == "actuariel" and cible in ("prime_unique", "prime_annuelle")


def _facteur_cible(df, cible, mode):
    if mode == "naif":
        return np.ones(len(df), dtype=float)
    A = df["A"].to_numpy(dtype=float)
    if cible == "reserve":
        return A
    # primes : on divise par la prime calculee sans mortalite,
    # le modele apprend seulement l'effet de la mortalite
    i = df["i"].to_numpy(dtype=float)
    n = df["n"].to_numpy(dtype=float)
    m_prime = df["m_prime"].to_numpy(dtype=float)
    prime_certaine = A * (1.0 + i) ** (-m_prime) * _annuite_certaine(n, i)
    if cible == "prime_unique":
        return prime_certaine
    # primes versees en debut d'annee pendant m ans
    m = df["m"].to_numpy(dtype=float)
    return prime_certaine / (_annuite_certaine(m, i) * (1.0 + i))


def _vers_euros(pred_raw, facteur, use_log):
    if use_log:
        return np.exp(np.clip(pred_raw, -20.0, 8.0)) * facteur
    return pred_raw * facteur


def _build_models(n_train, n_splits=None):
    k = min(5, max(1, n_train - 1))
    min_leaf = max(1, min(5, n_train // 4))

    models = {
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
            n_estimators=150,
            max_depth=12,
            min_samples_leaf=min_leaf,
            random_state=42,
            n_jobs=1,
        ),
        "HistGB": HistGradientBoostingRegressor(
            max_depth=4,
            learning_rate=0.08,
            max_iter=150,
            min_samples_leaf=min_leaf,
            random_state=42,
        ),
        "MLP": TransformedTargetRegressor(
            regressor=Pipeline([
                ("scaler", StandardScaler()),
                ("model", MLPRegressor(
                    hidden_layer_sizes=(64, 32),
                    alpha=1e-2,
                    max_iter=800,
                    random_state=42,
                )),
            ]),
            transformer=StandardScaler(),
        ),
    }

    params_info = {
        "KNN": f"k={k}, distance",
        "Ridge (Poly d=2)": "deg=2, alpha=1.0",
        "Random Forest": f"trees=150, depth=12, leaf={min_leaf}",
        "HistGB": f"depth=4, lr=0.08, iter=150, leaf={min_leaf}",
        "MLP": "layers=(64, 32), alpha=0.01",
    }

    grids = {}
    if n_splits is not None and n_splits >= 2:
        max_k_fold = max(1, (n_train * (n_splits - 1) // n_splits) - 1)
        ks = [v for v in (3, 5, 7, 10) if v <= max_k_fold]
        if not ks:
            ks = [1]
        grids = {
            "KNN": {"model__n_neighbors": ks, "model__weights": ["uniform", "distance"]},
            "Ridge (Poly d=2)": {"model__alpha": [0.1, 1.0, 10.0]},
            "Random Forest": {
                "max_depth": [8, 12, None],
                "min_samples_leaf": [1, 3],
            },
            "HistGB": {
                "max_depth": [3, 5],
                "learning_rate": [0.05, 0.1],
                "min_samples_leaf": [1, 5],
            },
            "MLP": {
                "regressor__model__hidden_layer_sizes": [(32,), (64, 32)],
                "regressor__model__alpha": [1e-3, 1e-2],
            },
        }
    return models, params_info, grids


def _formater_best_params(name, best_params):
    clean = {k.split("__")[-1]: v for k, v in best_params.items()}
    return ", ".join(f"{k}={v}" for k, v in clean.items())


def _r2(y, pred):
    if len(y) < 2:
        return None
    return float(r2_score(y, pred))


def _median_ape(y_true, y_pred):
    mask = np.abs(y_true) > 1e-6
    if not np.any(mask):
        return None
    return float(100.0 * np.median(np.abs(y_pred[mask] - y_true[mask]) / np.abs(y_true[mask])))


def _evaluer(y_train_eur, pred_train_eur, y_test_eur, pred_test_eur, cv_r2=None, fit_time=0.0):
    if len(y_test_eur) == 0:
        return {
            "r2_train": _r2(y_train_eur, pred_train_eur),
            "r2_test": None,
            "cv_r2": cv_r2,
            "mae": None,
            "rmse": None,
            "median_ape": None,
            "taux_sous_tarif": None,
            "fit_time": float(fit_time),
        }
    return {
        "r2_train": _r2(y_train_eur, pred_train_eur),
        "r2_test": _r2(y_test_eur, pred_test_eur),
        "cv_r2": cv_r2,
        "mae": float(mean_absolute_error(y_test_eur, pred_test_eur)),
        "rmse": float(root_mean_squared_error(y_test_eur, pred_test_eur)),
        "median_ape": _median_ape(y_test_eur, pred_test_eur),
        "taux_sous_tarif": float(100.0 * np.mean(pred_test_eur < y_test_eur)),
        "fit_time": float(fit_time),
    }


def _entrainer_une_cible(df, cible, mode, group_col=None, use_cv=False, progression=None):
    avec_t = (cible == "reserve")
    work = _ajouter_features_actuarielles(df, avec_t=avec_t) if mode == "actuariel" else df.copy()
    feat_cols = _get_feature_cols(cible, mode)

    X = work[feat_cols].to_numpy(dtype=float)
    y_eur = work[cible].to_numpy(dtype=float)
    facteur = _facteur_cible(work, cible, mode)
    use_log = _utilise_log(cible, mode)
    groups = work[group_col].to_numpy() if group_col is not None else None

    if work["contract_id"].nunique() < N_MIN_TEST:
        idx_train = np.arange(len(work))
        idx_test = np.array([], dtype=int)
    elif group_col is not None:
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        idx_train, idx_test = next(splitter.split(X, y_eur, groups=groups))
    else:
        idx = np.arange(len(work))
        idx_train, idx_test = train_test_split(idx, test_size=0.2, random_state=42)

    X_train, X_test = X[idx_train], X[idx_test]
    y_train_eur, y_test_eur = y_eur[idx_train], y_eur[idx_test]
    y_ratio = y_train_eur / facteur[idx_train]
    y_train = np.log(np.clip(y_ratio, 1e-12, None)) if use_log else y_ratio

    n_train_contrats = int(work.iloc[idx_train]["contract_id"].nunique())
    faire_cv = bool(use_cv and n_train_contrats >= N_MIN_CV)
    n_splits = min(5, n_train_contrats) if faire_cv else None
    models, params_info, grids = _build_models(len(idx_train), n_splits=n_splits)

    fitted = {}
    metrics = {}
    for name, model in models.items():
        if progression is not None:
            progression(cible, name)
        t0 = time.perf_counter()
        cv_r2 = None
        params_str = params_info[name]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            if faire_cv:
                if group_col is not None:
                    cv = GroupKFold(n_splits=n_splits)
                    cv_groups = groups[idx_train]
                else:
                    cv = KFold(n_splits=n_splits, shuffle=True, random_state=42)
                    cv_groups = None
                search = GridSearchCV(model, grids[name], cv=cv, scoring="r2", n_jobs=1)
                search.fit(X_train, y_train, groups=cv_groups)
                est = search.best_estimator_
                # R2 de validation croisee recalcule en euros, comme le R2 test
                pred_cv = cross_val_predict(est, X_train, y_train, cv=cv, groups=cv_groups)
                cv_r2 = _r2(y_train_eur, _vers_euros(pred_cv, facteur[idx_train], use_log))
                params_str = _formater_best_params(name, search.best_params_)
            else:
                est = model.fit(X_train, y_train)

        fit_time = time.perf_counter() - t0
        pred_train_eur = _vers_euros(est.predict(X_train), facteur[idx_train], use_log)
        if len(idx_test) > 0:
            pred_test_eur = _vers_euros(est.predict(X_test), facteur[idx_test], use_log)
        else:
            pred_test_eur = np.array([])

        m = _evaluer(y_train_eur, pred_train_eur, y_test_eur, pred_test_eur, cv_r2=cv_r2, fit_time=fit_time)
        m["params"] = params_str
        fitted[name] = est
        metrics[name] = m

    return {"models": fitted, "metrics": metrics, "features": feat_cols, "use_log": use_log}


def entrainer_modeles(df_contrats, df_reserves, mode="actuariel", use_cv=False, progression=None):
    # progression(cible, modele) est appelee avant chaque entrainement
    if mode not in ("actuariel", "naif"):
        raise ValueError(f"Mode inconnu : {mode}")

    return {
        "mode": mode,
        "use_cv": bool(use_cv),
        "n_contrats": len(df_contrats),
        "n_reserves": len(df_reserves),
        "cibles": {
            "prime_unique": _entrainer_une_cible(df_contrats, "prime_unique", mode, use_cv=use_cv, progression=progression),
            "prime_annuelle": _entrainer_une_cible(df_contrats, "prime_annuelle", mode, use_cv=use_cv, progression=progression),
            "reserve": _entrainer_une_cible(
                df_reserves, "reserve", mode, group_col="contract_id", use_cv=use_cv, progression=progression
            ),
        },
    }


def evaluer_sur_contrats(bundle, df_contrats_ext, df_reserves_ext):
    mode = bundle["mode"]
    resultats = {}
    for cible, df_src in (
        ("prime_unique", df_contrats_ext),
        ("prime_annuelle", df_contrats_ext),
        ("reserve", df_reserves_ext),
    ):
        avec_t = (cible == "reserve")
        work = _ajouter_features_actuarielles(df_src, avec_t=avec_t) if mode == "actuariel" else df_src.copy()
        cible_data = bundle["cibles"][cible]
        X = work[cible_data["features"]].to_numpy(dtype=float)
        y_true = work[cible].to_numpy(dtype=float)
        facteur = _facteur_cible(work, cible, mode)
        use_log = cible_data["use_log"]

        resultats[cible] = {}
        for name in MODEL_NAMES:
            y_pred = _vers_euros(cible_data["models"][name].predict(X), facteur, use_log)
            if avec_t:
                duree = (work["m_prime"] + work["n"]).to_numpy(dtype=float)
                y_pred = np.where(work["t"].to_numpy(dtype=float) > duree, 0.0, y_pred)
            resultats[cible][name] = {
                "r2": float(r2_score(y_true, y_pred)),
                "mae": float(mean_absolute_error(y_true, y_pred)),
                "rmse": float(root_mean_squared_error(y_true, y_pred)),
                "median_ape": _median_ape(y_true, y_pred),
                "taux_sous_tarif": float(100.0 * np.mean(y_pred < y_true)),
                "y_pred": y_pred,
            }
    return resultats


def _build_input_df(x, m, n, i, A, m_prime, gen, ts, mode, avec_t):
    df = pd.DataFrame({
        "x": [int(x)] * len(ts),
        "m": [int(m)] * len(ts),
        "m_prime": [int(m_prime)] * len(ts),
        "n": [int(n)] * len(ts),
        "i": [float(i)] * len(ts),
        "A": [float(A)] * len(ts),
        "gen": [int(gen)] * len(ts),
        "t": [int(t) for t in ts],
    })
    if mode == "actuariel":
        df = _ajouter_features_actuarielles(df, avec_t=avec_t)
    return df


def predire_contrat(bundle, x, m, n, i, A, m_prime, gen, t):
    mode = bundle["mode"]
    df_base = _build_input_df(x, m, n, i, A, m_prime, gen, [t], mode, avec_t=True)

    resultats = {}
    for cible in ("prime_unique", "prime_annuelle", "reserve"):
        cible_data = bundle["cibles"][cible]
        X = df_base[cible_data["features"]].to_numpy(dtype=float)
        facteur = _facteur_cible(df_base, cible, mode)[0]
        use_log = cible_data["use_log"]
        resultats[cible] = {}
        for name in MODEL_NAMES:
            raw = cible_data["models"][name].predict(X)[0]
            pred = float(_vers_euros(raw, facteur, use_log))
            if cible == "reserve" and t > m_prime + n:
                pred = 0.0
            resultats[cible][name] = pred
    return resultats


def predire_courbe_reserves(bundle, model_name, x, m, n, i, A, m_prime, gen, ts):
    mode = bundle["mode"]
    cible_data = bundle["cibles"]["reserve"]
    df_in = _build_input_df(x, m, n, i, A, m_prime, gen, ts, mode, avec_t=True)
    X = df_in[cible_data["features"]].to_numpy(dtype=float)
    facteur = _facteur_cible(df_in, "reserve", mode)
    preds = _vers_euros(cible_data["models"][model_name].predict(X), facteur, cible_data["use_log"])
    ts_arr = np.asarray(ts, dtype=float)
    preds = np.where(ts_arr > m_prime + n, 0.0, preds)
    return np.asarray(preds, dtype=float)
