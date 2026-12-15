from pathlib import Path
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

DEFAULT_TGF05_PATH = Path(__file__).resolve().parent / "data" / "TGH-TGF-05.xlsx"
_TGF05_CACHE = {}


def charger_tgf05(path=DEFAULT_TGF05_PATH):
    path_str = str(Path(path).resolve())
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


def prime_unique(table, x, n, i, A, m_prime, gen):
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
    pu = prime_unique(table, x, n, i, A, m_prime, gen)
    fp = facteur_primes(table, x, m, i, gen)
    if fp <= 0:
        raise ValueError("Facteur de prime annuelle nul")
    return float(pu / fp)


def reserve(table, x, m, n, i, A, m_prime, gen, t):
    t = int(t)
    if t < 0:
        raise ValueError("t doit etre positif ou nul")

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


def courbe_reserves(table, x, m, n, i, A, m_prime, gen):
    duree = max(m_prime + n, m)
    ts = list(range(0, duree + 1))
    vs = [reserve(table, x, m, n, i, A, m_prime, gen, t) for t in ts]
    return ts, vs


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
        m = int(rng.choice(M_VALS))
        m_prime = int(rng.choice(M_PRIME_VALS))
        n = int(rng.choice(N_VALS))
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

        duree = max(m_prime + n, m)
        dates_t = set(_echantillon_dates(duree, nb_points=8))
        dates_t.update([0, m_prime, duree])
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
