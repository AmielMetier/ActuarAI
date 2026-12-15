import tkinter as tk
from tkinter import messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from actuariat import (
    A_VALS,
    I_VALS,
    M_PRIME_VALS,
    M_VALS,
    N_VALS,
    X_VALS,
    charger_tgf05,
    courbe_reserves,
    generer_dataset,
    get_generation,
    get_lx,
    prime_annuelle,
    prime_unique,
    reserve,
)
from ml_models import MODEL_NAMES, N_MIN_TEST, entrainer_modeles, predire_contrat, predire_courbe_reserves


class ActuarAIApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("ActuarAI - Rente viagere temporaire differee (Draft v0.1)")
        self.geometry("1220x780")
        self.minsize(1050, 680)

        self.table_tgf05 = charger_tgf05()
        self.bundle = None
        self.last_preds = None

        self._init_vars()
        self._build_ui()
        self.entrainer_et_maj(initial=True)

    def _init_vars(self):
        self.var_N = tk.IntVar(value=100)
        self.var_mode = tk.StringVar(value="actuariel")
        self.var_seed = tk.IntVar(value=42)

        self.var_x = tk.IntVar(value=40)
        self.var_m = tk.IntVar(value=10)
        self.var_m_prime = tk.IntVar(value=10)
        self.var_n = tk.IntVar(value=20)
        self.var_i_pct = tk.DoubleVar(value=1.5)
        self.var_A = tk.DoubleVar(value=1000.0)
        self.var_t = tk.IntVar(value=5)
        self.var_gen = tk.IntVar(value=get_generation(40))

        self.var_ecart_modele = tk.StringVar(value="HistGB")
        self.var_cible_scores = tk.StringVar(value="prime_unique")
        self.var_statut = tk.StringVar(value="Pret")

    def _build_ui(self):
        main = ttk.Frame(self, padding=10)
        main.pack(fill=tk.BOTH, expand=True)

        left = ttk.Frame(main, width=310)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        left.pack_propagate(False)

        right = ttk.Frame(main)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self._build_left_panel(left)
        self._build_right_panel(right)

    def _build_left_panel(self, parent):
        # Bloc 1 : Dataset & ML
        box_ml = ttk.LabelFrame(parent, text="1. Dataset & Machine Learning", padding=10)
        box_ml.pack(fill=tk.X, pady=(0, 10))

        ttk.Label(box_ml, text="Taille dataset N (1 - 200) :").grid(row=0, column=0, sticky="w", pady=3)
        spin_n = ttk.Spinbox(box_ml, from_=1, to=200, textvariable=self.var_N, width=10)
        spin_n.grid(row=0, column=1, sticky="e", pady=3)

        ttk.Label(box_ml, text="Seed aleatoire :").grid(row=1, column=0, sticky="w", pady=3)
        spin_seed = ttk.Spinbox(box_ml, from_=0, to=9999, textvariable=self.var_seed, width=10)
        spin_seed.grid(row=1, column=1, sticky="e", pady=3)

        ttk.Label(box_ml, text="Approche ML :").grid(row=2, column=0, sticky="w", pady=(6, 2))
        frame_mode = ttk.Frame(box_ml)
        frame_mode.grid(row=2, column=1, sticky="e", pady=(6, 2))
        ttk.Radiobutton(frame_mode, text="Actuariel", variable=self.var_mode, value="actuariel",
                        command=self.entrainer_et_maj).pack(anchor="w")
        ttk.Radiobutton(frame_mode, text="Naif", variable=self.var_mode, value="naif",
                        command=self.entrainer_et_maj).pack(anchor="w")

        btn_train = ttk.Button(box_ml, text="Generer dataset & Entrainer", command=self.entrainer_et_maj)
        btn_train.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(10, 4))

        ttk.Label(box_ml, textvariable=self.var_statut, foreground="#333333", wraplength=270).grid(
            row=4, column=0, columnspan=2, sticky="w", pady=(2, 0)
        )
        box_ml.columnconfigure(0, weight=1)

        # Bloc 2 : Parametres contrat
        box_c = ttk.LabelFrame(parent, text="2. Parametres du contrat", padding=10)
        box_c.pack(fill=tk.X, pady=(0, 10))

        cb_x = ttk.Combobox(box_c, textvariable=self.var_x, values=X_VALS, width=10)
        self.var_x.trace_add("write", self._on_x_change)
        self._add_field(box_c, 0, "Age x :", cb_x)

        cb_m = ttk.Combobox(box_c, textvariable=self.var_m, values=M_VALS, width=10)
        self._add_field(box_c, 1, "Duree primes m :", cb_m)

        cb_mp = ttk.Combobox(box_c, textvariable=self.var_m_prime, values=M_PRIME_VALS, width=10)
        self._add_field(box_c, 2, "Differe m' :", cb_mp)

        cb_n = ttk.Combobox(box_c, textvariable=self.var_n, values=N_VALS, width=10)
        self._add_field(box_c, 3, "Duree rente n :", cb_n)

        i_pct_vals = [round(v * 100, 2) for v in I_VALS]
        cb_i = ttk.Combobox(box_c, textvariable=self.var_i_pct, values=i_pct_vals, width=10)
        self._add_field(box_c, 4, "Taux technique i (%) :", cb_i)

        cb_a = ttk.Combobox(box_c, textvariable=self.var_A, values=A_VALS, width=10)
        self._add_field(box_c, 5, "Montant rente A (EUR) :", cb_a)

        sp_t = ttk.Spinbox(box_c, from_=0, to=100, textvariable=self.var_t, width=10)
        self._add_field(box_c, 6, "Date reserve t :", sp_t)

        sp_g = ttk.Spinbox(box_c, from_=1900, to=2005, textvariable=self.var_gen, width=10)
        self._add_field(box_c, 7, "Generation (TGF05) :", sp_g)

        btn_calc = ttk.Button(box_c, text="Calculer", command=self.calculer)
        btn_calc.grid(row=8, column=0, columnspan=2, sticky="ew", pady=(10, 0))
        box_c.columnconfigure(0, weight=1)

        note = (
            "Convention gen. : min(2026 - x, 2005)\n"
            "Ex. x=20 en 2026 -> 2005 (plafond TGF05).\n"
            "Dataset : souscription entre 1996 et 2025."
        )
        ttk.Label(parent, text=note, foreground="#555555", justify=tk.LEFT).pack(anchor="w", padx=2)

    def _add_field(self, parent, row, label, widget):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=3)
        widget.grid(row=row, column=1, sticky="e", pady=3)

    def _build_right_panel(self, parent):
        # Tableau 1 : Prix & Reserves
        box_res = ttk.LabelFrame(parent, text="Resultats : Actuariel (TGF05) vs Machine Learning", padding=8)
        box_res.pack(fill=tk.X, pady=(0, 8))

        bar_res = ttk.Frame(box_res)
        bar_res.pack(fill=tk.X, pady=(0, 5))
        ttk.Label(bar_res, text="Afficher l'ecart pour :").pack(side=tk.LEFT)
        cb_ecart = ttk.Combobox(
            bar_res,
            textvariable=self.var_ecart_modele,
            values=MODEL_NAMES,
            width=18,
            state="readonly",
        )
        cb_ecart.pack(side=tk.LEFT, padx=(6, 0))
        cb_ecart.bind("<<ComboboxSelected>>", lambda _e: self.calculer())

        cols_res = ("grandeur", "actuariel", "knn", "ridge", "histgb", "ecart")
        self.tree_res = ttk.Treeview(box_res, columns=cols_res, show="headings", height=3)
        headers_res = {
            "grandeur": ("Grandeur", 150, "w"),
            "actuariel": ("Actuariel (EUR)", 125, "e"),
            "knn": ("KNN (EUR)", 115, "e"),
            "ridge": ("Ridge Poly (EUR)", 125, "e"),
            "histgb": ("HistGB (EUR)", 115, "e"),
            "ecart": ("Ecart ML - Act.", 170, "e"),
        }
        for k, (title, w, anchor) in headers_res.items():
            self.tree_res.heading(k, text=title)
            self.tree_res.column(k, width=w, anchor=anchor)
        self.tree_res.pack(fill=tk.X)

        # Tableau 2 : Scores & Hyperparametres
        box_sc = ttk.LabelFrame(parent, text="Performance & Parametres des modeles ML (jeu de test)", padding=8)
        box_sc.pack(fill=tk.X, pady=(0, 8))

        bar_sc = ttk.Frame(box_sc)
        bar_sc.pack(fill=tk.X, pady=(0, 5))
        ttk.Label(bar_sc, text="Cible :").pack(side=tk.LEFT)
        for val, txt in [
            ("prime_unique", "Prime unique"),
            ("prime_annuelle", "Prime annuelle"),
            ("reserve", "Reserves V(t)"),
        ]:
            ttk.Radiobutton(
                bar_sc,
                text=txt,
                variable=self.var_cible_scores,
                value=val,
                command=self._maj_tableau_scores,
            ).pack(side=tk.LEFT, padx=(8, 0))

        cols_sc = ("modele", "params", "r2_train", "r2_test", "mae", "rmse", "sous_tarif")
        self.tree_sc = ttk.Treeview(box_sc, columns=cols_sc, show="headings", height=3)
        headers_sc = {
            "modele": ("Modele", 130, "w"),
            "params": ("Parametres", 220, "w"),
            "r2_train": ("R2 train", 85, "e"),
            "r2_test": ("R2 test", 85, "e"),
            "mae": ("MAE (EUR)", 95, "e"),
            "rmse": ("RMSE (EUR)", 95, "e"),
            "sous_tarif": ("Sous-tarif (%)", 100, "e"),
        }
        for k, (title, w, anchor) in headers_sc.items():
            self.tree_sc.heading(k, text=title)
            self.tree_sc.column(k, width=w, anchor=anchor)
        self.tree_sc.pack(fill=tk.X)

        # Graphique matplotlib : trajectoire de reserve V_t
        box_plot = ttk.LabelFrame(parent, text="Trajectoire de reserve V(t) : Actuariel vs ML", padding=6)
        box_plot.pack(fill=tk.BOTH, expand=True)

        self.fig = Figure(figsize=(7, 3.6), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=box_plot)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _on_x_change(self, *_args):
        try:
            x = int(self.var_x.get())
            self.var_gen.set(get_generation(x))
        except Exception:
            pass

    def _nombre(self, var):
        try:
            return var.get()
        except tk.TclError:
            raise ValueError("Un champ est vide ou ne contient pas un nombre valide.")

    def _lire_contrat(self):
        x = int(self._nombre(self.var_x))
        m = int(self._nombre(self.var_m))
        m_prime = int(self._nombre(self.var_m_prime))
        n = int(self._nombre(self.var_n))
        i = float(self._nombre(self.var_i_pct)) / 100.0
        A = float(self._nombre(self.var_A))
        t = int(self._nombre(self.var_t))
        gen = int(self._nombre(self.var_gen))

        if x < 20 or x > 60:
            raise ValueError("L'age x doit etre compris entre 20 et 60 ans.")
        if m <= 0 or n <= 0 or A <= 0:
            raise ValueError("m, n et A doivent etre strictement positifs.")
        if m_prime < 0 or t < 0:
            raise ValueError("m' et t doivent etre positifs ou nuls.")
        if i < 0:
            raise ValueError("Le taux i ne peut pas etre negatif.")
        if gen not in self.table_tgf05.columns:
            raise ValueError("La generation doit etre comprise entre 1900 et 2005.")
        if get_lx(self.table_tgf05, x, gen) <= 0:
            col = self.table_tgf05[gen]
            age_min = col[col > 0].index[0]
            raise ValueError(f"Pour la generation {gen}, TGF05 commence a {age_min} ans (x={x} impossible).")
        return x, m, m_prime, n, i, A, t, gen

    def entrainer_et_maj(self, initial=False):
        try:
            N = int(self._nombre(self.var_N))
            if N < 1 or N > 200:
                raise ValueError("N doit etre compris entre 1 et 200.")
            seed = int(self._nombre(self.var_seed))
            mode = self.var_mode.get()

            df_contrats, df_reserves = generer_dataset(self.table_tgf05, N=N, seed=seed)
            self.bundle = entrainer_modeles(df_contrats, df_reserves, mode=mode)
            self.var_statut.set(
                f"Modele pret : N={N} contrats ({len(df_reserves)} pts V(t)), mode={mode}"
                + (" - N trop petit pour un score de test" if N < N_MIN_TEST else "")
            )
            self._maj_tableau_scores()
            self.calculer()
        except Exception as exc:
            if self.bundle is not None:
                self.var_mode.set(self.bundle["mode"])
            if initial:
                self.var_statut.set(f"Erreur init : {exc}")
            else:
                messagebox.showerror("Erreur entrainement", str(exc))

    def _maj_tableau_scores(self):
        for row in self.tree_sc.get_children():
            self.tree_sc.delete(row)
        if self.bundle is None:
            return

        cible = self.var_cible_scores.get()

        def fmt(val, dec, suffixe=""):
            return "n/d" if val is None else f"{val:.{dec}f}{suffixe}"

        metrics_dict = self.bundle["cibles"][cible]["metrics"]
        for name in MODEL_NAMES:
            m = metrics_dict[name]
            self.tree_sc.insert(
                "",
                tk.END,
                values=(
                    name,
                    m["params"],
                    fmt(m["r2_train"], 4),
                    fmt(m["r2_test"], 4),
                    fmt(m["mae"], 2),
                    fmt(m["rmse"], 2),
                    fmt(m["taux_sous_tarif"], 1, "%"),
                ),
            )

    def calculer(self):
        if self.bundle is None:
            return
        try:
            x, m, m_prime, n, i, A, t, gen = self._lire_contrat()

            pu_act = prime_unique(self.table_tgf05, x, n, i, A, m_prime, gen)
            pa_act = prime_annuelle(self.table_tgf05, x, m, n, i, A, m_prime, gen)
            vt_act = reserve(self.table_tgf05, x, m, n, i, A, m_prime, gen, t)

            preds = predire_contrat(self.bundle, x, m, n, i, A, m_prime, gen, t)
            self.last_preds = preds
            ref_model = self.var_ecart_modele.get()

            for row in self.tree_res.get_children():
                self.tree_res.delete(row)

            lignes = [
                ("Prime unique", pu_act, preds["prime_unique"]),
                ("Prime annuelle", pa_act, preds["prime_annuelle"]),
                (f"Reserve V(t={t})", vt_act, preds["reserve"]),
            ]
            for label, val_act, d_ml in lignes:
                if abs(val_act) < 1e-6:
                    val_act = 0.0  # evite d'afficher -0.00
                val_ref = d_ml[ref_model]
                diff = val_ref - val_act
                if val_act != 0:
                    ecart_str = f"{diff:+.2f} ({100.0 * diff / abs(val_act):+.1f}%)"
                else:
                    ecart_str = f"{diff:+.2f} (n/d)"
                self.tree_res.insert(
                    "",
                    tk.END,
                    values=(
                        label,
                        f"{val_act:,.2f}",
                        f"{d_ml['KNN']:,.2f}",
                        f"{d_ml['Ridge (Poly d=2)']:,.2f}",
                        f"{d_ml['HistGB']:,.2f}",
                        ecart_str,
                    ),
                )

            self._maj_graphique(x, m, m_prime, n, i, A, t, gen)
        except Exception as exc:
            messagebox.showerror("Erreur calcul", str(exc))

    def _maj_graphique(self, x, m, m_prime, n, i, A, t_sel, gen):
        ts, vs_act = courbe_reserves(self.table_tgf05, x, m, n, i, A, m_prime, gen)

        self.ax.clear()
        self.ax.plot(ts, vs_act, label="Actuariel (TGF05)", color="black", linewidth=2.2)

        styles = {
            "KNN": ("--", "#1f77b4"),
            "Ridge (Poly d=2)": ("-.", "#ff7f0e"),
            "HistGB": (":", "#2ca02c"),
        }
        for name in MODEL_NAMES:
            vs_ml = predire_courbe_reserves(self.bundle, name, x, m, n, i, A, m_prime, gen, ts)
            ls, col = styles[name]
            self.ax.plot(ts, vs_ml, linestyle=ls, color=col, linewidth=1.6, label=name)

        self.ax.axvline(t_sel, color="red", linestyle="--", alpha=0.6, label=f"t = {t_sel}")
        self.ax.axhline(0.0, color="gray", linewidth=0.7, alpha=0.6)
        self.ax.set_xlabel("Annee t")
        self.ax.set_ylabel("Reserve mathematique (EUR)")
        self.ax.set_title(
            f"x={x}, m={m}, m'={m_prime}, n={n}, i={i*100:.1f}%, A={A:.0f}, gen={gen} | mode={self.bundle['mode']}"
        )
        self.ax.grid(True, alpha=0.3)
        self.ax.legend(loc="best", fontsize=8)
        self.fig.tight_layout()
        self.canvas.draw()


if __name__ == "__main__":
    app = ActuarAIApp()
    app.mainloop()
