from pathlib import Path
import sys
import numpy as np
import pandas as pd

X_VALS = [20, 30, 40, 50, 60]
M_VALS = [1, 5, 10, 20, 30, 40]
M_PRIME_VALS = [0, 1, 5, 10, 20, 30, 40]
N_VALS = [1, 5, 10, 20, 30, 40]
I_VALS = [0.0, 0.005, 0.01, 0.015, 0.02, 0.025]
A_VALS = [50, 100, 200, 400, 800, 1000, 2000]

# annees de souscription couvertes par TGF05 pour tous les ages de X_VALS
ANNEE_MIN = 1996
ANNEE_MAX = 2025

_TGF05_CACHE = {}


def _tgf05_path():
    # Compatible execution normale et executable PyInstaller
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return base / "data" / "TGH-TGF-05.xlsx"


def charger_tgf05(path=None):
    target = Path(path) if path is not None else _tgf05_path()
    path_str = str(target.resolve())
    if path_str in _TGF05_CACHE:
        return _TGF05_CACHE[path_str]

    df = pd.read_excel(path_str, sheet_name="TGF", header=1).set_index("Age")
    df.columns = [int(c) for c in df.columns]
    df.index = df.index.astype(int)
    _TGF05_CACHE[path_str] = df
    return df


def get_generation(x, annee_ref=2026):
    # Plafonnement a 2005 car la table TGF05 ne couvre que 1900-2005
    return min(int(annee_ref) - int(x), 2005)


def get_lx(table, age, gen):
    age = int(age)
    gen = int(gen)
    if age < 0 or age > 121 or gen not in table.columns:
        return 0.0
    return float(table.loc[age, gen])


def verifier_contrat(table, x, m, n, i, A, m_prime, gen):
    if m < 1 or n < 1:
        raise ValueError("m et n doivent etre au moins egaux a 1.")
    if m_prime < 0:
        raise ValueError("m' doit etre positif ou nul.")
    if m > m_prime + n:
        raise ValueError("m doit etre inferieur ou egal a m' + n (primes avant la fin de la rente).")
    if A <= 0:
        raise ValueError("Le montant de la rente A doit etre strictement positif.")
    if i < 0:
        raise ValueError("Le taux technique i ne peut pas etre negatif.")
    if int(gen) not in table.columns:
        raise ValueError(f"La generation doit etre comprise entre {table.columns.min()} et {table.columns.max()}.")
    if get_lx(table, x, gen) <= 0:
        col = table[int(gen)]
        age_min = int(col[col > 0].index[0])
        raise ValueError(f"Pour la generation {int(gen)}, TGF05 commence a {age_min} ans (x={int(x)} impossible).")


def prime_unique(table, x, n, i, A, m_prime, gen):
    if n < 1 or m_prime < 0 or A <= 0 or i < 0:
        raise ValueError("Parametres invalides pour le calcul de la prime unique.")
    lx = get_lx(table, x, gen)
    if lx <= 0:
        raise ValueError(f"l_x nul pour age={x}, generation={gen}")

    v = 1.0 / (1.0 + i)
    somme = 0.0
    for k in range(m_prime + 1, m_prime + n + 1):
        somme += (v ** k) * (get_lx(table, x + k, gen) / lx)
    return float(A * somme)


def facteur_primes(table, x, m, i, gen):
    lx = get_lx(table, x, gen)
    if lx <= 0:
        raise ValueError(f"l_x nul pour age={x}, generation={gen}")

    v = 1.0 / (1.0 + i)
    somme = 0.0
    for k in range(0, m):
        somme += (v ** k) * (get_lx(table, x + k, gen) / lx)
    return float(somme)


def prime_annuelle(table, x, m, n, i, A, m_prime, gen):
    verifier_contrat(table, x, m, n, i, A, m_prime, gen)
    pu = prime_unique(table, x, n, i, A, m_prime, gen)
    fp = facteur_primes(table, x, m, i, gen)
    if fp <= 0:
        raise ValueError("Facteur de prime annuelle nul")
    return float(pu / fp)


def reserve(table, x, m, n, i, A, m_prime, gen, t):
    verifier_contrat(table, x, m, n, i, A, m_prime, gen)
    t = int(t)
    if t < 0:
        raise ValueError("t doit etre positif ou nul.")

    lxt = get_lx(table, x + t, gen)
    if lxt <= 0:
        return 0.0

    v = 1.0 / (1.0 + i)
    pa = prime_annuelle(table, x, m, n, i, A, m_prime, gen)

    vap_prestations = 0.0
    for k in range(max(m_prime + 1, t + 1), m_prime + n + 1):
        vap_prestations += A * (v ** (k - t)) * (get_lx(table, x + k, gen) / lxt)

    vap_primes = 0.0
    for k in range(t, m):
        vap_primes += pa * (v ** (k - t)) * (get_lx(table, x + k, gen) / lxt)

    return float(vap_prestations - vap_primes)


def reserve_recurrence(table, x, m, n, i, A, m_prime, gen):
    # Relation de recurrence de Fouret depuis V_0 = 0
    verifier_contrat(table, x, m, n, i, A, m_prime, gen)
    duree = m_prime + n
    pa = prime_annuelle(table, x, m, n, i, A, m_prime, gen)
    vs = [0.0] * (duree + 1)

    for t in range(duree):
        lxt = get_lx(table, x + t, gen)
        lxt1 = get_lx(table, x + t + 1, gen)
        if lxt <= 0 or lxt1 <= 0:
            break
        prime_t = pa if t < m else 0.0
        rente_t1 = A if (m_prime + 1 <= t + 1 <= duree) else 0.0
        pxt = lxt1 / lxt
        vs[t + 1] = (vs[t] + prime_t) * (1.0 + i) / pxt - rente_t1
    return vs


def courbe_reserves(table, x, m, n, i, A, m_prime, gen):
    verifier_contrat(table, x, m, n, i, A, m_prime, gen)
    duree = m_prime + n
    ts = list(range(0, duree + 1))
    vs = [reserve(table, x, m, n, i, A, m_prime, gen, t) for t in ts]
    return ts, vs


def detail_calcul(table, x, m, n, i, A, m_prime, gen):
    # une ligne par annee, pour montrer d'ou viennent les primes et les reserves
    pa = prime_annuelle(table, x, m, n, i, A, m_prime, gen)
    lx = get_lx(table, x, gen)
    lignes = []
    for k in range(0, m_prime + n + 1):
        lxk = get_lx(table, x + k, gen)
        survie = lxk / lx
        vk = (1.0 + i) ** (-k)
        prime = pa if k < m else 0.0
        rente = A if k > m_prime else 0.0
        lignes.append({
            "k": k,
            "age": x + k,
            "lx": lxk,
            "survie": survie,
            "vk": vk,
            "prime": prime,
            "rente": rente,
            "va_prime": prime * vk * survie,
            "va_rente": rente * vk * survie,
            "reserve": reserve(table, x, m, n, i, A, m_prime, gen, k),
        })
    return lignes


def _echantillon_dates(duree, nb_points=8):
    if duree <= nb_points - 1:
        return list(range(0, duree + 1))
    dates = np.linspace(0, duree, nb_points)
    return sorted({int(round(d)) for d in dates})


def generer_dataset(table, N, seed=42):
    rng = np.random.default_rng(seed)
    contrats = []
    reserves_rows = []
    deja_tires = set()

    while len(contrats) < int(N):
        cid = len(contrats)
        x = int(rng.choice(X_VALS))
        m_prime = int(rng.choice(M_PRIME_VALS))
        n = int(rng.choice(N_VALS))
        m_possibles = [v for v in M_VALS if v <= m_prime + n]
        m = int(rng.choice(m_possibles))
        i = float(rng.choice(I_VALS))
        A = float(rng.choice(A_VALS))
        annee = int(rng.integers(ANNEE_MIN, ANNEE_MAX + 1))
        gen = annee - x

        # pas deux fois le meme contrat
        if (x, m, m_prime, n, i, A, gen) in deja_tires:
            continue
        deja_tires.add((x, m, m_prime, n, i, A, gen))

        pu = prime_unique(table, x, n, i, A, m_prime, gen)
        pa = prime_annuelle(table, x, m, n, i, A, m_prime, gen)

        contrats.append({
            "contract_id": cid,
            "x": x,
            "m": m,
            "m_prime": m_prime,
            "n": n,
            "i": i,
            "A": A,
            "gen": gen,
            "prime_unique": pu,
            "prime_annuelle": pa,
        })

        duree = m_prime + n
        dates_t = set(_echantillon_dates(duree, nb_points=8))
        dates_t.update([0, m_prime, min(m, duree), duree])
        for t in sorted(dates_t):
            vt = reserve(table, x, m, n, i, A, m_prime, gen, t)
            reserves_rows.append({
                "contract_id": cid,
                "x": x,
                "m": m,
                "m_prime": m_prime,
                "n": n,
                "i": i,
                "A": A,
                "gen": gen,
                "t": int(t),
                "reserve": vt,
            })

    return pd.DataFrame(contrats), pd.DataFrame(reserves_rows)
