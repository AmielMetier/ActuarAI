import math
import threading
import tkinter as tk
from tkinter import messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from actuariat import (
    A_VALS, I_VALS, M_PRIME_VALS, M_VALS, N_VALS, X_VALS, charger_tgf05, courbe_reserves, detail_calcul,
    generer_dataset, get_generation, prime_annuelle, prime_unique, reserve, verifier_contrat,
)
from guide import Guide, fenetre_accueil, image_formule, premier_lancement
from ml_models import (
    MODE_LABELS, MODEL_NAMES, N_MIN_CV, N_MIN_TEST, entrainer_modeles, predire_contrat, predire_courbe_reserves,
)
from style import (
    ACCENT, ACCENT_CLAIR, BLEU_NUIT, COULEURS_MODELES, FOND, SUR_MAC, TEXTE, TEXTE_2,
    activer_haute_resolution, appliquer_style, carte, chemin_icone, gras, police,
)

AUTEURS = "Amiel Metier, Tahitoa Senis, Nicolas Muratore, Lucas Diguet, Gabriel Ferré"
FORMATION = "Polytech Nice Sophia, MAM parcours IMAFA, 2026-2027"

TITRES_CIBLES = {
    "prime_unique": "Prime unique",
    "prime_annuelle": "Prime annuelle",
    "reserve": "Réserves V(t)",
}


def nombre_fr(val, dec=2, signe=False):
    if round(val, dec) == 0:
        val = 0.0  # evite d'afficher -0,00
    txt = f"{val:{'+' if signe else ''},.{dec}f}"
    espace = "\u00a0" if SUR_MAC else "\u202f"  # l'espace fine se voit mal dans la police du Mac
    return txt.replace(",", espace).replace(".", ",")


class ActuarAIApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("ActuarAI - Tarification et provisionnement d'une rente viagère (TGF05)")
        self.k = appliquer_style(self)
        largeur = min(self.px(1280), int(self.winfo_screenwidth() * 0.95))
        hauteur = min(self.px(820), int(self.winfo_screenheight() * (0.85 if SUR_MAC else 0.9)))  # place pour le Dock
        self.geometry(f"{largeur}x{hauteur}")
        self.minsize(min(self.px(1200), largeur), min(self.px(700), hauteur))
        try:
            self.iconbitmap(default=str(chemin_icone()))
        except tk.TclError:
            pass

        self.table_tgf05 = charger_tgf05()
        self.bundle = None
        self.df_contrats = None
        self.df_reserves = None

        self.thread = None
        self.resultat = None
        self.erreur = None
        self.etapes_faites = 0
        self.etape_texte = ""

        self.creer_variables()
        self.creer_interface()
        self.entrainer_et_maj()

    def px(self, v):
        return int(round(v * self.k))

    def creer_variables(self):
        self.var_N = tk.IntVar(value=200)
        self.var_mode = tk.StringVar(value="actuariel")
        self.var_seed = tk.IntVar(value=42)
        self.var_use_cv = tk.BooleanVar(value=False)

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
        self.var_statut = tk.StringVar(value="Prêt")
        self.var_warn_test = tk.StringVar(value="")
        self.var_resume_data = tk.StringVar(value="Aucun jeu de données.")

    def creer_interface(self):
        bandeau = tk.Frame(self, bg=BLEU_NUIT, padx=self.px(16), pady=self.px(8))
        bandeau.pack(fill=tk.X)
        tk.Label(bandeau, text="ActuarAI", bg=BLEU_NUIT, fg="white",
                 font=gras(15)).pack(side=tk.LEFT)
        tk.Label(bandeau, text="Rente viagère temporaire différée, table TGF05", bg=BLEU_NUIT,
                 fg="#c5d5e0", font=police(10)).pack(side=tk.LEFT, padx=self.px(14), pady=(self.px(4), 0))

        credits = tk.Frame(bandeau, bg=BLEU_NUIT)
        credits.pack(side=tk.RIGHT)
        tk.Label(credits, text=AUTEURS, bg=BLEU_NUIT, fg="white", font=police(9)).pack(anchor="e")
        tk.Label(credits, text=FORMATION, bg=BLEU_NUIT, fg="#c5d5e0", font=police(8)).pack(anchor="e")

        main = tk.Frame(self, bg=FOND, padx=self.px(12), pady=self.px(10))
        main.pack(fill=tk.BOTH, expand=True)

        left = tk.Frame(main, bg=FOND, width=self.px(300))
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(0, self.px(12)))
        left.pack_propagate(False)

        right = tk.Frame(main, bg=FOND)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.creer_panneau_gauche(left)
        self.creer_panneau_droit(right)

    def choix(self, parent, options, variable, command=None):
        cadre = ttk.Frame(parent)
        boutons = []
        for j, (val, txt) in enumerate(options):
            rb = ttk.Radiobutton(cadre, text=txt, variable=variable, value=val,
                                 command=command, style="Choix.Toolbutton")
            rb.grid(row=0, column=j, sticky="ew", padx=(0 if j == 0 else self.px(4), 0))
            cadre.columnconfigure(j, weight=1, uniform="choix")
            boutons.append(rb)
        return cadre, boutons

    def creer_panneau_gauche(self, parent):
        box_ml = carte(parent, self.px(12))
        box_ml.pack(fill=tk.X, pady=(0, self.px(10)))
        box_ml.columnconfigure(0, weight=1)

        ttk.Label(box_ml, text="Données et modèles", style="Titre.TLabel").grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, self.px(4))
        )
        spin_n = ttk.Spinbox(box_ml, from_=1, to=200, textvariable=self.var_N, width=8)
        self.ajouter_champ(box_ml, 1, "Contrats N (1 à 200)", spin_n)

        spin_seed = ttk.Spinbox(box_ml, from_=0, to=9999, textvariable=self.var_seed, width=8)
        self.ajouter_champ(box_ml, 2, "Graine aléatoire", spin_seed)

        cadre_mode, rb_mode = self.choix(
            box_ml, [("actuariel", "Actuariel"), ("naif", "Normal (brut)")],
            self.var_mode, self.entrainer_et_maj,
        )
        cadre_mode.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(self.px(6), self.px(4)))

        cadre_cv, rb_cv = self.choix(box_ml, [(False, "Non"), (True, "Oui")], self.var_use_cv)
        self.ajouter_champ(box_ml, 4, "Optimiser par CV (lent)", cadre_cv)

        btn_train = ttk.Button(box_ml, text="Générer et entraîner", command=self.entrainer_et_maj)
        btn_train.grid(row=5, column=0, columnspan=2, sticky="ew", pady=(self.px(6), self.px(4)))

        self.barre = ttk.Progressbar(box_ml, maximum=len(TITRES_CIBLES) * len(MODEL_NAMES))
        self.barre.grid(row=6, column=0, columnspan=2, sticky="ew", pady=(self.px(4), self.px(4)))

        ttk.Label(box_ml, textvariable=self.var_statut, style="Note.TLabel",
                  wraplength=self.px(280)).grid(row=7, column=0, columnspan=2, sticky="w")
        self.boutons_entrainement = [spin_n, spin_seed, *rb_mode, *rb_cv, btn_train]

        box_c = carte(parent, self.px(12))
        box_c.pack(fill=tk.X)
        box_c.columnconfigure(0, weight=1)

        ttk.Label(box_c, text="Contrat", style="Titre.TLabel").grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, self.px(4))
        )
        self.var_x.trace_add("write", self.changer_generation)
        listes = [
            ("Âge x", self.var_x, X_VALS),
            ("Durée des primes m", self.var_m, M_VALS),
            ("Différé m'", self.var_m_prime, M_PRIME_VALS),
            ("Durée de la rente n", self.var_n, N_VALS),
            ("Taux technique i (%)", self.var_i_pct, [round(v * 100, 2) for v in I_VALS]),
            ("Rente annuelle A (€)", self.var_A, A_VALS),
        ]
        for ligne, (label, var, valeurs) in enumerate(listes, start=1):
            self.ajouter_champ(box_c, ligne, label, ttk.Combobox(box_c, textvariable=var, values=valeurs, width=8))

        sp_t = ttk.Spinbox(box_c, from_=0, to=100, textvariable=self.var_t, width=8)
        self.ajouter_champ(box_c, 7, "Date de la réserve t", sp_t)
        sp_g = ttk.Spinbox(box_c, from_=1900, to=2005, textvariable=self.var_gen, width=8)
        self.ajouter_champ(box_c, 8, "Génération", sp_g)

        ttk.Button(box_c, text="Calculer", command=self.calculer).grid(
            row=9, column=0, columnspan=2, sticky="ew", pady=(self.px(8), self.px(4))
        )
        ttk.Label(box_c, text="Contrainte : m ≤ m' + n", style="Note.TLabel").grid(
            row=10, column=0, columnspan=2, sticky="w"
        )

    def ajouter_champ(self, parent, row, label, widget):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=self.px(2))
        widget.grid(row=row, column=1, sticky="ew", pady=self.px(2))

    def creer_panneau_droit(self, parent):
        self.notebook = ttk.Notebook(parent)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        onglets = [
            ("Primes et réserves", self.creer_onglet_prix),
            ("Détail du calcul", self.creer_onglet_detail),
            ("Scores des modèles", self.creer_onglet_ml),
            ("Jeu de données", self.creer_onglet_data),
            ("Guide", self.creer_onglet_guide),
        ]
        for titre, construire in onglets:
            tab = ttk.Frame(self.notebook, padding=self.px(14))
            self.notebook.add(tab, text=titre)
            construire(tab)

    def tableau(self, parent, headers, height):
        tree = ttk.Treeview(parent, columns=list(headers), show="headings", height=height)
        for col, (title, w, anchor) in headers.items():
            tree.heading(col, text=title, anchor=anchor)
            tree.column(col, width=self.px(w), anchor=anchor)
        tree.tag_configure("impair", background="#f7f9fb")
        return tree

    def ajouter_ligne(self, tree, valeurs):
        tag = "impair" if len(tree.get_children()) % 2 else "pair"
        tree.insert("", tk.END, values=valeurs, tags=(tag,))

    def graphique(self, parent):
        fig = Figure(figsize=(5, 2.5), dpi=100, layout="constrained")
        canvas = FigureCanvasTkAgg(fig, master=parent)
        zone = canvas.get_tk_widget()
        zone.configure(highlightthickness=0)
        zone.pack(fill=tk.BOTH, expand=True)

        def ajuster(_event):
            # sur un ecran haute resolution, matplotlib agrandit la figure sans la recaler
            zone.after_idle(lambda: zone.event_generate(
                "<Configure>", width=zone.winfo_width(), height=zone.winfo_height()
            ))

        def redimensionner(event):
            # efface l'ancienne image, sinon il reste des pixels au bord
            canvas._tkphoto.blank()
            canvas.resize(event)

        zone.bind("<Configure>", redimensionner)
        zone.bind("<Map>", ajuster, add="+")
        return fig, fig.add_subplot(111), canvas

    def creer_onglet_prix(self, parent):
        bar = ttk.Frame(parent)
        bar.pack(fill=tk.X, pady=(0, self.px(10)))
        ttk.Label(bar, text="Calcul actuariel comparé à").pack(side=tk.LEFT)
        cb_ecart = ttk.Combobox(
            bar, textvariable=self.var_ecart_modele, values=MODEL_NAMES, width=17, state="readonly"
        )
        cb_ecart.pack(side=tk.LEFT, padx=(self.px(8), 0))
        cb_ecart.bind("<<ComboboxSelected>>", lambda _e: self.calculer())

        rangee = ttk.Frame(parent)
        rangee.pack(fill=tk.X, pady=(0, self.px(12)))
        self.cartes_res = []
        for j in range(3):
            c = carte(rangee, self.px(10))
            c.grid(row=0, column=j, sticky="nsew", padx=(0 if j == 0 else self.px(10), 0))
            rangee.columnconfigure(j, weight=1, uniform="res")
            labels = [ttk.Label(c, style=s) for s in ("Note.TLabel", "Chiffre.TLabel", "Note.TLabel", "Note.TLabel")]
            for lab in labels:
                lab.pack(anchor="w")
            self.cartes_res.append(labels)

        self.tree_res = self.tableau(parent, {
            "grandeur": ("En euros", 130, "w"),
            "actuariel": ("Actuariel", 105, "e"),
            "knn": ("KNN", 95, "e"),
            "ridge": ("Ridge", 95, "e"),
            "rf": ("Random Forest", 105, "e"),
            "histgb": ("HistGB", 95, "e"),
            "mlp": ("MLP", 95, "e"),
        }, height=3)
        self.tree_res.pack(fill=tk.X, pady=(0, self.px(12)))

        self.fig, self.ax, self.canvas = self.graphique(parent)

    def creer_onglet_detail(self, parent):
        rangee = ttk.Frame(parent)
        rangee.pack(fill=tk.X, pady=(0, self.px(10)))
        formules = [
            ("Prime unique", r"$\Pi=A\,\sum_{k=m'+1}^{m'+n}v^k\,{}_kp_x$"),
            ("Prime annuelle", r"$P=\Pi\;/\;\sum_{k=0}^{m-1}v^k\,{}_kp_x$"),
            ("Réserve", r"$V(t)=\mathrm{rentes}-\mathrm{primes\ \grave{a}\ venir}$"),
        ]
        self.images_formules = [image_formule(f, self.k, 11) for _, f in formules]
        self.labels_detail = []
        for j, (titre, _) in enumerate(formules):
            c = carte(rangee, self.px(10))
            c.grid(row=0, column=j, sticky="nsew", padx=(0 if j == 0 else self.px(10), 0))
            rangee.columnconfigure(j, weight=1, uniform="detail")
            ttk.Label(c, text=titre, style="Titre.TLabel").pack(anchor="w")
            ttk.Label(c, image=self.images_formules[j]).pack(anchor="w", expand=True, pady=self.px(4))
            lab = ttk.Label(c, style="Note.TLabel")
            lab.pack(anchor="w")
            self.labels_detail.append(lab)

        self.var_bilan = tk.StringVar()
        ttk.Label(parent, textvariable=self.var_bilan, style="Note.TLabel").pack(anchor="w", pady=(0, self.px(8)))

        frame = ttk.Frame(parent)
        frame.pack(fill=tk.BOTH, expand=True)
        self.tree_detail = self.tableau(frame, {
            "k": ("Année k", 65, "e"),
            "age": ("Âge", 50, "e"),
            "lx": ("Survivantes", 90, "e"),
            "survie": ("Survie", 70, "e"),
            "vk": ("vᵏ", 70, "e"),
            "prime": ("Prime", 90, "e"),
            "rente": ("Rente", 90, "e"),
            "va_prime": ("Prime act.", 95, "e"),
            "va_rente": ("Rente act.", 95, "e"),
            "reserve": ("Réserve V(k)", 100, "e"),
        }, height=8)
        self.tree_detail.tag_configure("date_t", background=ACCENT_CLAIR)
        scroll_y = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=self.tree_detail.yview)
        self.tree_detail.configure(yscrollcommand=scroll_y.set)
        scroll_y.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree_detail.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    def creer_onglet_guide(self, parent):
        self.guide = Guide(parent, self.k)
        self.guide.pack(fill=tk.BOTH, expand=True)

    def ouvrir_guide(self):
        self.guide.debut()
        self.notebook.select(self.guide.master)

    def creer_onglet_ml(self, parent):
        cadre_cible, _ = self.choix(
            parent, list(TITRES_CIBLES.items()), self.var_cible_scores, self.maj_onglet_ml
        )
        cadre_cible.pack(anchor="w", pady=(0, self.px(10)))

        self.tree_sc = self.tableau(parent, {
            "modele": ("Modèle", 122, "w"),
            "params": ("Paramètres", 226, "w"),
            "r2_train": ("R² train", 66, "e"),
            "r2_test": ("R² test", 70, "e"),
            "cv_r2": ("R² CV", 62, "e"),
            "mae": ("MAE (€)", 72, "e"),
            "med_ape": ("Err. méd.", 68, "e"),
            "sous_tarif": ("Sous-tarif", 72, "e"),
            "temps": ("Temps (s)", 70, "e"),
        }, height=5)
        self.tree_sc.pack(fill=tk.X, pady=(0, self.px(4)))
        ttk.Label(parent, textvariable=self.var_warn_test, style="Alerte.TLabel").pack(
            anchor="w", pady=(0, self.px(6))
        )
        self.fig_sc, self.ax_sc, self.canvas_sc = self.graphique(parent)

    def creer_onglet_data(self, parent):
        ttk.Label(parent, textvariable=self.var_resume_data).pack(anchor="w", pady=(0, self.px(10)))

        frame = ttk.Frame(parent)
        frame.pack(fill=tk.BOTH, expand=True)
        self.tree_data = self.tableau(frame, {
            "id": ("N°", 55, "e"),
            "x": ("x", 50, "e"),
            "m": ("m", 50, "e"),
            "mp": ("m'", 50, "e"),
            "n": ("n", 50, "e"),
            "i": ("i (%)", 65, "e"),
            "A": ("A (€)", 85, "e"),
            "gen": ("Génération", 85, "e"),
            "pu": ("Prime unique (€)", 135, "e"),
            "pa": ("Prime annuelle (€)", 140, "e"),
        }, height=10)

        scroll_y = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=self.tree_data.yview)
        self.tree_data.configure(yscrollcommand=scroll_y.set)
        scroll_y.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree_data.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    def changer_generation(self, *_args):
        try:
            self.var_gen.set(get_generation(self.var_x.get()))
        except tk.TclError:
            pass  # champ vide pendant la saisie

    def nombre(self, var):
        try:
            return var.get()
        except tk.TclError:
            raise ValueError("Un champ est vide ou ne contient pas un nombre valide.")

    def lire_contrat(self):
        x = self.nombre(self.var_x)
        m = self.nombre(self.var_m)
        m_prime = self.nombre(self.var_m_prime)
        n = self.nombre(self.var_n)
        i = self.nombre(self.var_i_pct) / 100
        A = self.nombre(self.var_A)
        t = self.nombre(self.var_t)
        gen = self.nombre(self.var_gen)

        if x < 20 or x > 60:
            raise ValueError("L'âge x doit être compris entre 20 et 60 ans.")
        if t < 0:
            raise ValueError("t doit être positif ou nul.")
        verifier_contrat(self.table_tgf05, x, m, n, i, A, m_prime, gen)
        return x, m, m_prime, n, i, A, t, gen

    def activer_boutons(self, state):
        for w in self.boutons_entrainement:
            w.configure(state=state)

    def entrainer_et_maj(self):
        try:
            N = self.nombre(self.var_N)
            if N < 1 or N > 200:
                raise ValueError("N doit être compris entre 1 et 200.")
            seed = self.nombre(self.var_seed)
        except ValueError as exc:
            self.var_mode.set(self.bundle["mode"])  # on garde le mode des modeles deja entraines
            messagebox.showerror("Erreur entraînement", str(exc))
            return
        mode = self.var_mode.get()
        use_cv = self.var_use_cv.get()

        self.resultat = None
        self.erreur = None
        self.activer_boutons("disabled")
        self.barre["value"] = 0
        self.etapes_faites = -1
        self.etape_texte = "Tirage des contrats..."

        def progression(cible, modele):
            self.etapes_faites += 1
            self.etape_texte = f"{TITRES_CIBLES[cible]} : {modele}..."

        def travail():
            try:
                df_c, df_r = generer_dataset(self.table_tgf05, N=N, seed=seed)
                bundle = entrainer_modeles(df_c, df_r, mode=mode, use_cv=use_cv, progression=progression)
                self.resultat = (df_c, df_r, bundle)
            except Exception as exc:
                self.erreur = exc

        self.thread = threading.Thread(target=travail, daemon=True)
        self.thread.start()
        self.after(100, self.verifier_fin_entrainement)

    def verifier_fin_entrainement(self):
        if self.thread.is_alive():
            self.barre["value"] = max(self.etapes_faites, 0)
            self.var_statut.set(self.etape_texte)
            self.after(100, self.verifier_fin_entrainement)
            return

        self.activer_boutons("normal")
        if self.erreur is not None:
            self.barre["value"] = 0
            self.var_statut.set("Entraînement interrompu")
            if self.bundle is not None:
                self.var_mode.set(self.bundle["mode"])
            messagebox.showerror("Erreur entraînement", str(self.erreur))
            return

        self.barre["value"] = self.barre["maximum"]
        self.df_contrats, self.df_reserves, self.bundle = self.resultat

        N = len(self.df_contrats)
        use_cv = self.bundle["use_cv"]
        msg = f"Prêt : {N} contrats, {len(self.df_reserves)} points V(t), mode {MODE_LABELS[self.bundle['mode']]}"
        if N < N_MIN_TEST:
            msg += " (trop petit pour un jeu de test)"
        elif use_cv and N < N_MIN_CV + 2:
            msg += " (CV ignorée, N trop petit)"
        elif use_cv:
            msg += " (avec CV)"
        self.var_statut.set(msg)

        self.maj_onglet_ml()
        self.maj_onglet_data()
        self.calculer()

    def maj_onglet_ml(self):
        for row in self.tree_sc.get_children():
            self.tree_sc.delete(row)
        self.ax_sc.clear()
        if self.bundle is None:
            return

        n_contrats = self.bundle["n_contrats"]
        if n_contrats < N_MIN_TEST:
            self.var_warn_test.set("Jeu de données trop petit pour évaluer sur un jeu de test.")
        else:
            n_test = math.ceil(0.2 * n_contrats)
            if n_test < 20:
                self.var_warn_test.set(
                    f"Jeu de test réduit ({n_test} contrats) : R² sensible aux cas extrêmes, regarder aussi l'erreur médiane."
                )
            else:
                self.var_warn_test.set("")

        cible = self.var_cible_scores.get()

        def fmt(val, dec, suffixe=""):
            return "n/d" if val is None else nombre_fr(val, dec) + suffixe

        metrics_dict = self.bundle["cibles"][cible]["metrics"]
        r2_vals = []
        for name in MODEL_NAMES:
            m = metrics_dict[name]
            self.ajouter_ligne(
                self.tree_sc,
                (
                    name,
                    m["params"],
                    fmt(m["r2_train"], 3),
                    fmt(m["r2"], 3),
                    fmt(m["cv_r2"], 3),
                    fmt(m["mae"], 2),
                    fmt(m["median_ape"], 1, " %"),
                    fmt(m["taux_sous_tarif"], 1, " %"),
                    fmt(m["fit_time"], 2),
                ),
            )
            r2_vals.append(m["r2"])

        noms = MODEL_NAMES[::-1]
        vals = r2_vals[::-1]
        # barres coupees a -1 pour qu'un tres mauvais R2 n'ecrase pas les autres
        vals_plot = [0.0 if v is None else max(-1.0, v) for v in vals]
        self.ax_sc.barh(noms, vals_plot, height=0.4, color=ACCENT)
        self.ax_sc.axvline(0.0, color=TEXTE_2, linewidth=0.8)
        for idx, v in enumerate(vals):
            self.ax_sc.annotate(
                fmt(v, 3), (max(vals_plot[idx], 0.0), idx), xytext=(5, 0),
                textcoords="offset points", va="center",
            )
        min_x = min(0.0, min(vals_plot) - 0.1)
        self.ax_sc.set_xlim(min_x, 1.12)
        self.ax_sc.set_xlabel("R² sur le jeu de test")
        label_mode = MODE_LABELS[self.bundle["mode"]]
        self.ax_sc.set_title(f"{TITRES_CIBLES[cible]}, mode {label_mode}, N = {n_contrats}")
        self.ax_sc.grid(True, axis="x")
        self.ax_sc.tick_params(length=0)
        self.canvas_sc.draw()

    def maj_onglet_data(self):
        for row in self.tree_data.get_children():
            self.tree_data.delete(row)

        df = self.df_contrats
        self.var_resume_data.set(
            f"{len(df)} contrats et {len(self.df_reserves)} points de réserve.   "
            f"Prime unique : moyenne {nombre_fr(df['prime_unique'].mean(), 0)} €, "
            f"médiane {nombre_fr(df['prime_unique'].median(), 0)} €.   "
            f"Prime annuelle : moyenne {nombre_fr(df['prime_annuelle'].mean(), 0)} €, "
            f"médiane {nombre_fr(df['prime_annuelle'].median(), 0)} €."
        )
        for row in df.itertuples(index=False):
            self.ajouter_ligne(
                self.tree_data,
                (
                    row.contract_id,
                    row.x,
                    row.m,
                    row.m_prime,
                    row.n,
                    nombre_fr(row.i * 100, 1),
                    nombre_fr(row.A, 0),
                    row.gen,
                    nombre_fr(row.prime_unique),
                    nombre_fr(row.prime_annuelle),
                ),
            )

    def calculer(self):
        if self.bundle is None:
            return
        try:
            x, m, m_prime, n, i, A, t, gen = self.lire_contrat()

            pu_act = prime_unique(self.table_tgf05, x, n, i, A, m_prime, gen)
            pa_act = prime_annuelle(self.table_tgf05, x, m, n, i, A, m_prime, gen)
            vt_act = reserve(self.table_tgf05, x, m, n, i, A, m_prime, gen, t)

            preds = predire_contrat(self.bundle, x, m, n, i, A, m_prime, gen, t)
            ref_model = self.var_ecart_modele.get()

            for row in self.tree_res.get_children():
                self.tree_res.delete(row)

            lignes = [
                ("Prime unique", pu_act, preds["prime_unique"]),
                ("Prime annuelle", pa_act, preds["prime_annuelle"]),
                (f"Réserve à t = {t}", vt_act, preds["reserve"]),
            ]
            for (label, val_act, d_ml), (lab_nom, lab_val, lab_ml, lab_ecart) in zip(lignes, self.cartes_res):
                if abs(val_act) < 1e-6:
                    val_act = 0.0
                val_ref = d_ml[ref_model]
                diff = val_ref - val_act
                ecart_str = f"Écart : {nombre_fr(diff, signe=True)} €"
                if val_act != 0:
                    ecart_str += f" ({nombre_fr(100.0 * diff / abs(val_act), 1, signe=True)} %)"
                lab_nom.configure(text=label)
                lab_val.configure(text=f"{nombre_fr(val_act)} €")
                lab_ml.configure(text=f"{ref_model} : {nombre_fr(val_ref)} €")
                lab_ecart.configure(text=ecart_str)
                self.ajouter_ligne(
                    self.tree_res,
                    (label, nombre_fr(val_act), *[nombre_fr(d_ml[nom]) for nom in MODEL_NAMES]),
                )

            self.maj_detail(x, m, m_prime, n, i, A, t, gen, pu_act, pa_act, vt_act)
            self.maj_graphique(x, m, m_prime, n, i, A, t, gen)
        except Exception as exc:
            messagebox.showerror("Erreur calcul", str(exc))

    def maj_detail(self, x, m, m_prime, n, i, A, t, gen, pu, pa, vt):
        lignes = detail_calcul(self.table_tgf05, x, m, n, i, A, m_prime, gen)
        total_primes = sum(q["va_prime"] for q in lignes)
        total_rentes = sum(q["va_rente"] for q in lignes)

        # valeurs vues depuis la date t : on divise par v^t et par la survie jusqu'a t
        rentes_t = primes_t = 0.0
        if t < len(lignes) and lignes[t]["survie"] > 0:
            base = lignes[t]["vk"] * lignes[t]["survie"]
            rentes_t = sum(q["va_rente"] for q in lignes if q["k"] > t) / base
            primes_t = sum(q["va_prime"] for q in lignes if q["k"] >= t) / base

        textes = [
            f"{nombre_fr(A, 0)} × {nombre_fr(pu / A, 4)} = {nombre_fr(pu)} €",
            f"{nombre_fr(pu)} / {nombre_fr(pu / pa, 4)} = {nombre_fr(pa)} €" if pa > 0 else "Prime nulle",
            f"t = {t} : {nombre_fr(rentes_t)} - {nombre_fr(primes_t)} = {nombre_fr(vt)} €",
        ]
        for lab, txt in zip(self.labels_detail, textes):
            lab.configure(text=txt)
        self.var_bilan.set(
            f"Équilibre à la souscription : primes actualisées {nombre_fr(total_primes)} €, "
            f"rentes actualisées {nombre_fr(total_rentes)} €. "
            "« Act. » : montant × vᵏ × survie. La ligne colorée est la date t."
        )

        self.tree_detail.delete(*self.tree_detail.get_children())
        for q in lignes:
            self.ajouter_ligne(self.tree_detail, (
                q["k"], q["age"], nombre_fr(q["lx"], 0), nombre_fr(q["survie"], 4), nombre_fr(q["vk"], 4),
                nombre_fr(q["prime"]), nombre_fr(q["rente"]), nombre_fr(q["va_prime"]),
                nombre_fr(q["va_rente"]), nombre_fr(q["reserve"]),
            ))
        if t < len(lignes):
            ligne_t = self.tree_detail.get_children()[t]
            self.tree_detail.item(ligne_t, tags=("date_t",))
        # garder la ligne t visible
        debut = 0 if t < 8 or t >= len(lignes) else t - 3
        self.tree_detail.yview_moveto(debut / len(lignes))

    def maj_graphique(self, x, m, m_prime, n, i, A, t_sel, gen):
        ts, vs_act = courbe_reserves(self.table_tgf05, x, m, n, i, A, m_prime, gen)

        self.ax.clear()
        self.ax.plot(ts, vs_act, label="Actuariel", color=TEXTE, linewidth=2.6)

        choisi = self.var_ecart_modele.get()
        for name in MODEL_NAMES:
            vs_ml = predire_courbe_reserves(self.bundle, name, x, m, n, i, A, m_prime, gen, ts)
            if name == choisi:
                trait = {"linestyle": "-", "linewidth": 2.0, "zorder": 3}
            else:
                trait = {"linestyle": "--", "linewidth": 1.2}
            self.ax.plot(ts, vs_ml, color=COULEURS_MODELES[name], label=name, **trait)

        self.ax.axvline(t_sel, color=TEXTE_2, linestyle=":", linewidth=1.2, label=f"t = {t_sel}")
        self.ax.axhline(0.0, color=TEXTE_2, linewidth=0.7)
        self.ax.set_xlabel("Année t")
        self.ax.set_ylabel("Réserve V(t) en €")
        self.ax.yaxis.set_major_formatter(lambda v, _pos: nombre_fr(v, 0))
        label_mode = MODE_LABELS[self.bundle["mode"]]
        self.ax.set_title(
            f"x = {x}, m = {m}, m' = {m_prime}, n = {n}, i = {nombre_fr(i * 100, 1)} %, "
            f"A = {nombre_fr(A, 0)} €, génération {gen}, mode {label_mode}"
        )
        self.ax.grid(True)
        self.ax.tick_params(length=0)
        self.ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=7, frameon=False,
                       columnspacing=1.4, handlelength=1.8)
        self.canvas.draw()


if __name__ == "__main__":
    activer_haute_resolution()
    app = ActuarAIApp()
    app.update()
    try:
        # ecran de demarrage, present seulement dans l'executable
        import pyi_splash
        pyi_splash.close()
    except ImportError:
        pass
    if premier_lancement():
        fenetre_accueil(app, app.k, app.ouvrir_guide)
    app.mainloop()
