import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from actuariat import (
    ANNEE_MAX,
    ANNEE_MIN,
    charger_tgf05,
    courbe_reserves,
    detail_calcul,
    generer_dataset,
    get_lx,
    prime_annuelle,
    prime_unique,
    reserve_recurrence,
    verifier_contrat,
)
from ml_models import MODEL_NAMES, entrainer_modeles, predire_contrat, predire_courbe_reserves


def test_tgf05_valeurs_officielles():
    table = charger_tgf05()
    assert get_lx(table, 1, 1996) == 99738.0
    assert get_lx(table, 1, 2005) == 99745.0
    assert get_lx(table, 24, 1996) == 99310.0
    assert get_lx(table, 125, 1996) == 0.0


def test_m_egal_1_prime_annuelle_egale_prime_unique():
    table = charger_tgf05()
    pu = prime_unique(table, 40, 20, 0.015, 1000.0, 10, 1986)
    pa = prime_annuelle(table, 40, 1, 20, 0.015, 1000.0, 10, 1986)
    assert np.isclose(pu, pa, rtol=1e-12)


def test_homogeneite_montant_rente():
    table = charger_tgf05()
    pu1 = prime_unique(table, 30, 20, 0.01, 100.0, 10, 1990)
    pu2 = prime_unique(table, 30, 20, 0.01, 700.0, 10, 1990)
    assert np.isclose(7.0 * pu1, pu2, rtol=1e-12)
    _, v1 = courbe_reserves(table, 30, 10, 20, 0.01, 100.0, 10, 1990)
    _, v2 = courbe_reserves(table, 30, 10, 20, 0.01, 700.0, 10, 1990)
    assert np.allclose(7.0 * np.array(v1), np.array(v2), rtol=1e-12)


def test_taux_nul():
    table = charger_tgf05()
    lx = get_lx(table, 50, 1970)
    attendu = sum(get_lx(table, 50 + k, 1970) / lx for k in range(6, 16))
    pu = prime_unique(table, 50, 10, 0.0, 1.0, 5, 1970)
    assert np.isclose(pu, attendu, rtol=1e-12)


def test_recurrence_fouret():
    table = charger_tgf05()
    df_c, _ = generer_dataset(table, N=200, seed=7)
    for row in df_c.itertuples(index=False):
        _, vs_prosp = courbe_reserves(
            table, row.x, row.m, row.n, row.i, row.A, row.m_prime, row.gen
        )
        vs_rec = reserve_recurrence(
            table, row.x, row.m, row.n, row.i, row.A, row.m_prime, row.gen
        )
        assert np.allclose(vs_prosp, vs_rec, rtol=1e-7, atol=1e-6)
        assert abs(vs_prosp[0]) < 1e-8
        assert abs(vs_prosp[-1]) < 1e-6
        # Si les primes sont payees avant le debut de la rente, la reserve reste >= 0
        if row.m <= max(1, row.m_prime):
            assert min(vs_prosp) >= -1e-6


def test_rejet_parametres_invalides():
    table = charger_tgf05()
    # m > m' + n
    with pytest.raises(ValueError):
        verifier_contrat(table, 40, 20, 5, 0.015, 1000.0, 10, 1986)
    # generation hors table
    with pytest.raises(ValueError):
        verifier_contrat(table, 40, 10, 20, 0.015, 1000.0, 10, 2006)
    # age non couvert pour generation ancienne
    with pytest.raises(ValueError):
        verifier_contrat(table, 40, 10, 20, 0.015, 1000.0, 10, 1930)


def test_dataset_contraintes_et_sans_doublons():
    table = charger_tgf05()
    df_c, df_r = generer_dataset(table, N=200, seed=42)
    assert len(df_c) == 200
    assert (df_c["m"] <= df_c["m_prime"] + df_c["n"]).all()
    annees = df_c["gen"] + df_c["x"]
    assert ((annees >= ANNEE_MIN) & (annees <= ANNEE_MAX)).all()
    cles = df_c[["x", "m", "m_prime", "n", "i", "A", "gen"]].drop_duplicates()
    assert len(cles) == 200
    assert len(df_r) > len(df_c)


@pytest.mark.parametrize("N", [1, 2, 5, 40])
@pytest.mark.parametrize("mode", ["naif", "actuariel"])
def test_pipeline_ml_tailles_variees(N, mode):
    table = charger_tgf05()
    df_c, df_r = generer_dataset(table, N=N, seed=123)
    bundle = entrainer_modeles(df_c, df_r, mode=mode, use_cv=False)
    preds = predire_contrat(bundle, 40, 10, 20, 0.015, 1000.0, 10, 1986, 5)
    for cible in ("prime_unique", "prime_annuelle", "reserve"):
        for name in MODEL_NAMES:
            val = preds[cible][name]
            assert np.isfinite(val)
            if mode == "actuariel" and cible in ("prime_unique", "prime_annuelle"):
                assert val > 0.0

    # apres la fin du contrat, la reserve ML doit valoir 0
    preds_fin = predire_contrat(bundle, 40, 10, 20, 0.015, 1000.0, 10, 1986, 35)
    for name in MODEL_NAMES:
        assert preds_fin["reserve"][name] == 0.0
    courbe = predire_courbe_reserves(bundle, "HistGB", 40, 10, 20, 0.015, 1000.0, 10, 1986, [0, 10, 30, 35])
    assert courbe[-1] == 0.0


@pytest.mark.parametrize("mode", ["naif", "actuariel"])
def test_pipeline_ml_avec_cv_et_primes_positives(mode):
    table = charger_tgf05()
    df_c, df_r = generer_dataset(table, N=30, seed=55)
    bundle = entrainer_modeles(df_c, df_r, mode=mode, use_cv=True)
    for cible in ("prime_unique", "prime_annuelle", "reserve"):
        for name in MODEL_NAMES:
            m = bundle["cibles"][cible]["metrics"][name]
            assert m["cv_r2"] is not None
            assert np.isfinite(m["cv_r2"])

    if mode == "actuariel":
        df_ext, _ = generer_dataset(table, N=100, seed=777)
        for row in df_ext.itertuples(index=False):
            p = predire_contrat(bundle, row.x, row.m, row.n, row.i, row.A, row.m_prime, row.gen, 0)
            for name in MODEL_NAMES:
                assert p["prime_unique"][name] > 0.0
                assert p["prime_annuelle"][name] > 0.0


def test_detail_calcul():
    table = charger_tgf05()
    df_c, _ = generer_dataset(table, N=50, seed=3)
    for row in df_c.itertuples(index=False):
        lignes = detail_calcul(table, row.x, row.m, row.n, row.i, row.A, row.m_prime, row.gen)
        assert np.isclose(sum(q["va_rente"] for q in lignes), row.prime_unique, rtol=1e-10)
        assert np.isclose(sum(q["va_prime"] for q in lignes), row.prime_unique, rtol=1e-10)


def test_accueil_une_seule_fois(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    from guide import premier_lancement
    assert premier_lancement()
    assert not premier_lancement()
