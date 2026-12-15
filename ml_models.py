import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

MODEL_NAMES = ["KNN", "Ridge (Poly d=2)", "HistGB"]
N_MIN_TEST = 5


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
        duree = np.maximum(out["m_prime"] + out["n"], out["m"]).astype(float)
        out["ratio_t"] = out["t"].astype(float) / np.maximum(duree, 1.0)

        m_arr = out["m"].to_numpy(dtype=float)
        t_arr = out["t"].to_numpy(dtype=float)
        # age atteint et durees restantes a la date t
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


def _facteur_cible(df, cible, mode):
    # le modele predit cible / facteur, puis on remultiplie par le facteur
    if mode == "naif":
        return np.ones(len(df))
    A = df["A"].to_numpy(dtype=float)
    if cible != "prime_annuelle":
        return A
    # prime annuelle : on divise aussi par l'annuite certaine (debut d'annee) sur m ans
    i = df["i"].to_numpy(dtype=float)
    m = df["m"].to_numpy(dtype=float)
    a_m = _annuite_certaine(m, i) * (1.0 + i)
    return A / a_m


def _build_models(n_train):
    k = min(5, max(1, n_train - 1))
    min_leaf = max(1, min(5, n_train // 4))

    knn = Pipeline([
        ("scaler", StandardScaler()),
        ("model", KNeighborsRegressor(n_neighbors=k)),
    ])
    ridge = Pipeline([
        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=1.0)),
    ])
    hgb = HistGradientBoostingRegressor(
        max_depth=4,
        min_samples_leaf=min_leaf,
        random_state=42,
    )

    params_info = {
        "KNN": f"k={k}, StandardScaler",
        "Ridge (Poly d=2)": "deg=2, alpha=1.0",
        "HistGB": f"max_depth=4, min_leaf={min_leaf}",
    }
    return {
        "KNN": knn,
        "Ridge (Poly d=2)": ridge,
        "HistGB": hgb,
    }, params_info


def _r2(y, pred):
    # le R2 n'est pas defini avec moins de 2 points
    if len(y) < 2:
        return None
    return float(r2_score(y, pred))


def _evaluer(y_train_eur, pred_train_eur, y_test_eur, pred_test_eur):
    if len(y_test_eur) == 0:
        return {
            "r2_train": _r2(y_train_eur, pred_train_eur),
            "r2_test": None,
            "mae": None,
            "rmse": None,
            "taux_sous_tarif": None,
        }
    return {
        "r2_train": _r2(y_train_eur, pred_train_eur),
        "r2_test": _r2(y_test_eur, pred_test_eur),
        "mae": float(mean_absolute_error(y_test_eur, pred_test_eur)),
        "rmse": float(root_mean_squared_error(y_test_eur, pred_test_eur)),
        "taux_sous_tarif": float(100.0 * np.mean(pred_test_eur < y_test_eur)),
    }


def _entrainer_une_cible(df, cible, mode, group_col=None):
    avec_t = (cible == "reserve")
    work = _ajouter_features_actuarielles(df, avec_t=avec_t) if mode == "actuariel" else df.copy()
    feat_cols = _get_feature_cols(cible, mode)

    X = work[feat_cols].to_numpy(dtype=float)
    y_eur = work[cible].to_numpy(dtype=float)
    facteur = _facteur_cible(work, cible, mode)

    if work["contract_id"].nunique() < N_MIN_TEST:
        # trop peu de contrats pour garder un jeu de test
        idx_train = np.arange(len(work))
        idx_test = np.array([], dtype=int)
    elif group_col is not None:
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        idx_train, idx_test = next(splitter.split(X, y_eur, groups=work[group_col]))
    else:
        idx = np.arange(len(work))
        idx_train, idx_test = train_test_split(idx, test_size=0.2, random_state=42)

    X_train, X_test = X[idx_train], X[idx_test]
    y_train_eur, y_test_eur = y_eur[idx_train], y_eur[idx_test]
    y_train = y_train_eur / facteur[idx_train]

    models, params_info = _build_models(len(idx_train))

    fitted = {}
    metrics = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred_train_eur = model.predict(X_train) * facteur[idx_train]
        if len(idx_test) > 0:
            pred_test_eur = model.predict(X_test) * facteur[idx_test]
        else:
            pred_test_eur = np.array([])

        m = _evaluer(y_train_eur, pred_train_eur, y_test_eur, pred_test_eur)
        m["params"] = params_info[name]
        fitted[name] = model
        metrics[name] = m

    return {"models": fitted, "metrics": metrics, "features": feat_cols}


def entrainer_modeles(df_contrats, df_reserves, mode="actuariel"):
    if mode not in ("actuariel", "naif"):
        raise ValueError(f"Mode inconnu : {mode}")

    res = {
        "mode": mode,
        "n_contrats": len(df_contrats),
        "cibles": {
            "prime_unique": _entrainer_une_cible(df_contrats, "prime_unique", mode),
            "prime_annuelle": _entrainer_une_cible(df_contrats, "prime_annuelle", mode),
            "reserve": _entrainer_une_cible(df_reserves, "reserve", mode, group_col="contract_id"),
        },
    }
    return res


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
        resultats[cible] = {}
        for name in MODEL_NAMES:
            pred = float(cible_data["models"][name].predict(X)[0]) * facteur
            if cible == "reserve" and t > max(m_prime + n, m):
                pred = 0.0  # contrat termine
            resultats[cible][name] = float(pred)
    return resultats


def predire_courbe_reserves(bundle, model_name, x, m, n, i, A, m_prime, gen, ts):
    mode = bundle["mode"]
    cible_data = bundle["cibles"]["reserve"]
    df_in = _build_input_df(x, m, n, i, A, m_prime, gen, ts, mode, avec_t=True)
    X = df_in[cible_data["features"]].to_numpy(dtype=float)
    preds = cible_data["models"][model_name].predict(X)
    if mode == "actuariel":
        preds = preds * float(A)
    return np.asarray(preds, dtype=float)
