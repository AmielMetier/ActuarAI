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


def charger_tgf05():
    # dans l'executable, PyInstaller place les donnees dans le dossier sys._MEIPASS
    dossier = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    df = pd.read_excel(dossier / "data" / "TGH-TGF-05.xlsx", sheet_name="TGF", header=1).set_index("Age")
    df.columns = [int(c) for c in df.columns]
    return df


def get_generation(x, annee_ref=2026):
    # Plafonnement a 2005 car la table TGF05 ne couvre que 1900-2005
    return min(annee_ref - x, 2005)


def get_lx(table, age, gen):
    if age > 121:
        return 0.0
    return float(table.loc[age, gen])


def verifier_contrat(table, x, m, n, i, A, m_prime, gen):
    if m < 1 or n < 1:
        raise ValueError("m et n doivent être au moins égaux à 1.")
    if m_prime < 0:
        raise ValueError("m' doit être positif ou nul.")
    if m > m_prime + n:
        raise ValueError("m doit être inférieur ou égal à m' + n (primes avant la fin de la rente).")
    if A <= 0:
        raise ValueError("Le montant de la rente A doit être strictement positif.")
    if i < 0:
        raise ValueError("Le taux technique i ne peut pas être négatif.")
    if gen not in table.columns:
        raise ValueError(f"La génération doit être comprise entre {table.columns.min()} et {table.columns.max()}.")
    if get_lx(table, x, gen) <= 0:
        age_min = table.index[table[gen] > 0][0]
        raise ValueError(f"Pour la génération {gen}, TGF05 commence à {age_min} ans (x={x} impossible).")


# Les fonctions suivantes supposent un contrat valide (voir verifier_contrat)

def prime_unique(table, x, n, i, A, m_prime, gen):
    lx = get_lx(table, x, gen)
    v = 1 / (1 + i)
    somme = 0
    for k in range(m_prime + 1, m_prime + n + 1):
        somme += v ** k * (get_lx(table, x + k, gen) / lx)
    return A * somme


def facteur_primes(table, x, m, i, gen):
    # valeur de m primes de 1 euro payees en debut d'annee
    lx = get_lx(table, x, gen)
    v = 1 / (1 + i)
    somme = 0
    for k in range(m):
        somme += v ** k * (get_lx(table, x + k, gen) / lx)
    return somme


def prime_annuelle(table, x, m, n, i, A, m_prime, gen):
    return prime_unique(table, x, n, i, A, m_prime, gen) / facteur_primes(table, x, m, i, gen)


def reserve(table, x, m, n, i, A, m_prime, gen, t):
    # methode prospective : rentes a venir moins primes a venir
    lxt = get_lx(table, x + t, gen)
    if lxt == 0:
        return 0.0
    v = 1 / (1 + i)
    prime = prime_annuelle(table, x, m, n, i, A, m_prime, gen)

    rentes = 0
    for k in range(max(m_prime, t) + 1, m_prime + n + 1):
        rentes += A * v ** (k - t) * (get_lx(table, x + k, gen) / lxt)
    primes = 0
    for k in range(t, m):
        primes += prime * v ** (k - t) * (get_lx(table, x + k, gen) / lxt)
    return float(rentes - primes)


def reserve_recurrence(table, x, m, n, i, A, m_prime, gen):
    # relation de Fouret en partant de V(0) = 0, sert a verifier la methode prospective
    pa = prime_annuelle(table, x, m, n, i, A, m_prime, gen)
    vs = [0.0]
    for t in range(m_prime + n):
        if get_lx(table, x + t + 1, gen) == 0:
            vs.append(0.0)  # fin de la table, plus aucune survivante
            continue
        p = get_lx(table, x + t + 1, gen) / get_lx(table, x + t, gen)
        prime = pa if t < m else 0
        rente = A if t + 1 > m_prime else 0
        vs.append((vs[t] + prime) * (1 + i) / p - rente)
    return vs


def courbe_reserves(table, x, m, n, i, A, m_prime, gen):
    ts = list(range(m_prime + n + 1))
    return ts, [reserve(table, x, m, n, i, A, m_prime, gen, t) for t in ts]


def detail_calcul(table, x, m, n, i, A, m_prime, gen):
    # une ligne par annee, pour montrer d'ou viennent les primes et les reserves
    pa = prime_annuelle(table, x, m, n, i, A, m_prime, gen)
    lx = get_lx(table, x, gen)
    lignes = []
    for k in range(m_prime + n + 1):
        lxk = get_lx(table, x + k, gen)
        survie = lxk / lx
        vk = (1 + i) ** (-k)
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


def dates_reserves(m, m_prime, n):
    # 8 dates reparties sur le contrat, plus la fin du differe et la fin des primes
    dates = {round(d) for d in np.linspace(0, m_prime + n, 8)}
    return sorted(dates | {m_prime, m})


def generer_dataset(table, N, seed=42):
    rng = np.random.default_rng(seed)
    contrats = []
    reserves = []
    deja_tires = set()

    while len(contrats) < N:
        x = int(rng.choice(X_VALS))
        m_prime = int(rng.choice(M_PRIME_VALS))
        n = int(rng.choice(N_VALS))
        m = int(rng.choice([v for v in M_VALS if v <= m_prime + n]))
        i = float(rng.choice(I_VALS))
        A = float(rng.choice(A_VALS))
        gen = int(rng.integers(ANNEE_MIN, ANNEE_MAX + 1)) - x

        # pas deux fois le meme contrat
        if (x, m, m_prime, n, i, A, gen) in deja_tires:
            continue
        deja_tires.add((x, m, m_prime, n, i, A, gen))

        contrat = {"contract_id": len(contrats), "x": x, "m": m, "m_prime": m_prime, "n": n, "i": i, "A": A, "gen": gen}
        for t in dates_reserves(m, m_prime, n):
            reserves.append({**contrat, "t": t, "reserve": reserve(table, x, m, n, i, A, m_prime, gen, t)})
        contrat["prime_unique"] = prime_unique(table, x, n, i, A, m_prime, gen)
        contrat["prime_annuelle"] = prime_annuelle(table, x, m, n, i, A, m_prime, gen)
        contrats.append(contrat)

    return pd.DataFrame(contrats), pd.DataFrame(reserves)
