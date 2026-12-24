import io
import os
import tkinter as tk
from pathlib import Path
from tkinter import ttk

from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import math_to_image

from style import ACCENT_CLAIR, ACCENT_FONCE, BLEU_NUIT, CARTE, SUR_MAC, TEXTE, gras, police

# Chaque section est une liste de blocs :
# "p" paragraphe, "h" sous-titre, "f" formule, "d" (terme, definition)
SECTIONS = [
    ("Prise en main", [
        ("p", "ActuarAI calcule le prix et les réserves d'une rente viagère temporaire différée. "
              "Il donne le résultat exact avec les formules actuarielles et la table TGF05, puis le "
              "compare aux estimations de cinq modèles d'apprentissage automatique."),
        ("h", "Première utilisation"),
        ("d", "1. Données", "Choisir le nombre de contrats N, puis cliquer sur « Générer et entraîner ». "
                            "La barre indique le modèle en cours."),
        ("d", "2. Contrat", "Remplir les paramètres du contrat dans la colonne de gauche, puis cliquer sur "
                            "« Calculer »."),
        ("d", "3. Lecture", "Lire les résultats dans les onglets."),
        ("h", "Les onglets"),
        ("d", "Primes et réserves", "Les deux primes, la réserve à la date t et la courbe des réserves. La liste "
                                    "en haut choisit le modèle comparé au calcul actuariel."),
        ("d", "Détail du calcul", "Le calcul actuariel du contrat saisi, année par année."),
        ("d", "Scores des modèles", "La précision des cinq modèles sur des contrats qu'ils n'ont pas vus."),
        ("d", "Jeu de données", "Les contrats tirés au hasard qui servent à entraîner et à tester les modèles."),
    ]),
    ("Paramètres", [
        ("h", "Contrat"),
        ("d", "Âge x", "Âge de l'assurée à la souscription, de 20 à 60 ans."),
        ("d", "Durée des primes m", "Nombre de primes annuelles, payées en début d'année tant que l'assurée est en vie."),
        ("d", "Différé m'", "Nombre d'années d'attente. La première rente est versée à la fin de l'année m' + 1."),
        ("d", "Durée de la rente n", "Nombre maximum de rentes, versées en fin d'année si l'assurée est en vie."),
        ("d", "Taux technique i", "Taux d'intérêt annuel utilisé pour actualiser."),
        ("d", "Rente annuelle A", "Montant versé chaque année, en euros."),
        ("d", "Date de la réserve t", "Nombre d'années écoulées depuis la souscription."),
        ("d", "Génération", "Année de naissance. Elle est remplie automatiquement à partir de l'âge et reste "
                            "modifiable. La table couvre 1900 à 2005."),
        ("p", "Il faut m ≤ m' + n. Sinon, l'assurée paierait encore des primes après sa dernière rente et la "
              "réserve deviendrait négative."),
        ("h", "Données et modèles"),
        ("d", "Contrats N", "Taille du jeu de données, de 1 à 200."),
        ("d", "Graine aléatoire", "Avec la même graine et le même N, on retrouve les mêmes contrats."),
        ("d", "Actuariel ou Normal", "Façon de présenter les données aux modèles, voir « Modèles »."),
        ("d", "Optimiser par CV", "Recherche des meilleurs réglages, voir « Scores et CV »."),
    ]),
    ("Calcul actuariel", [
        ("h", "Survie et actualisation"),
        ("p", "La table TGF05 donne le nombre de survivantes à chaque âge pour chaque année de naissance. La "
              "probabilité d'être en vie k années après la souscription est le rapport entre deux valeurs de la "
              "table. Un euro versé dans k ans est actualisé avec le facteur v puissance k."),
        ("f", r"${}_kp_x=\dfrac{\ell_{x+k}}{\ell_x}\qquad\qquad v=\dfrac{1}{1+i}$"),
        ("h", "Prime unique"),
        ("p", "C'est la valeur actuelle probable de toutes les rentes. Chaque rente est actualisée, puis "
              "multipliée par la probabilité que l'assurée soit en vie pour la recevoir."),
        ("f", r"$\Pi=A\,\sum_{k=m'+1}^{m'+n}v^k\,{}_kp_x$"),
        ("h", "Prime annuelle"),
        ("p", "La prime unique est répartie sur m versements. On divise par la valeur actuelle probable de "
              "1 € payé au début de chaque année."),
        ("f", r"$P=\Pi\;/\;\sum_{k=0}^{m-1}v^k\,{}_kp_x$"),
        ("h", "Réserve"),
        ("p", "La réserve à la date t est ce que l'assureur doit avoir de côté : la valeur des rentes à venir, "
              "moins celle des primes qui restent à recevoir. Elle est calculée juste après le versement de la "
              "rente de la date t et juste avant le paiement de la prime."),
        ("f", r"$V(t)=A\,\sum_{k=\max(m',\,t)+1}^{m'+n}v^{k-t}\,{}_{k-t}p_{x+t}\;-\;P\,\sum_{k=t}^{m-1}v^{k-t}\,{}_{k-t}p_{x+t}$"),
        ("h", "Vérification par récurrence"),
        ("p", "On peut aussi passer d'une année à la suivante en partant de V(0) = 0, avec la relation de Fouret. "
              "Les tests du projet vérifient que les deux méthodes donnent la même réserve."),
        ("f", r"$V(t+1)=\dfrac{(V(t)+P_t)\,(1+i)}{p_{x+t}}-R_{t+1}$"),
        ("p", "P(t) est la prime payée à la date t et R(t+1) la rente versée à la date t + 1. Elles valent 0 quand "
              "il n'y a rien à payer."),
    ]),
    ("Modèles", [
        ("p", "Chaque modèle apprend à retrouver le résultat du calcul actuariel à partir des contrats du jeu de "
              "données. Il y a un entraînement par modèle pour la prime unique, un pour la prime annuelle et un "
              "pour les réserves."),
        ("d", "KNN", "Fait la moyenne des contrats les plus proches, avec plus de poids pour les plus ressemblants."),
        ("d", "Ridge", "Régression sur un polynôme de degré 2, avec une pénalité qui limite les coefficients."),
        ("d", "Random Forest", "Moyenne de 150 arbres de décision."),
        ("d", "HistGB", "Suite d'arbres où chacun corrige l'erreur des précédents."),
        ("d", "MLP", "Réseau de neurones avec deux couches cachées de 64 et 32 neurones."),
    ]),
    ("Normal ou Actuariel", [
        ("p", "Ce bouton change seulement la façon d'entraîner les modèles. Les contrats, les cinq modèles et le "
              "calcul actuariel de référence restent les mêmes. Le mode Actuariel reste donc une estimation par "
              "les modèles, à ne pas confondre avec le calcul actuariel."),
        ("h", "Mode Normal (brut)"),
        ("p", "Le modèle reçoit les paramètres du contrat et doit prédire directement un montant en euros. Il doit "
              "tout retrouver seul à partir des exemples : l'effet du taux, des durées, de la rente et de la mortalité."),
        ("h", "Mode Actuariel"),
        ("p", "On calcule d'abord le prix du contrat sans mortalité, comme si l'assuré était sûr d'être en vie à "
              "chaque versement. Ce prix dépend seulement de la rente, du taux et des durées. Le modèle "
              "apprend ensuite la correction à appliquer à cause de la mortalité, et on multiplie les deux."),
        ("h", "Exemple"),
        ("p", "Prime unique du contrat affiché à l'ouverture, avec HistGB et 200 contrats (graine 42) :"),
        ("d", "Calcul exact", "14 447 €"),
        ("d", "Mode Normal", "Le modèle prédit directement environ 11 798 €, soit 18 % de moins que le calcul exact."),
        ("d", "Mode Actuariel", "Le prix sans mortalité est de 14 794 €. Le modèle prédit une correction d'environ 0,971, "
                                "ce qui donne 14 369 €, soit 0,5 % de moins que le calcul exact."),
        ("h", "Dans le détail"),
        ("p", "Le modèle apprend le logarithme de la correction, ce qui donne toujours des primes positives :"),
        ("f", r"$y=\ln\left(\dfrac{\Pi}{A\,v^{m'}\,a_{n}}\right)\qquad\qquad a_{n}=\dfrac{1-v^n}{i}$"),
        ("p", "Si i = 0, a(n) vaut n. Pour la prime annuelle, on divise aussi par la valeur sans mortalité de m primes de 1 €. Les réserves "
              "sont divisées par A, et le modèle reçoit en plus la réserve calculée sans mortalité. Aucune valeur "
              "de TGF05 n'est donnée aux modèles en entrée."),
    ]),
    ("Scores et CV", [
        ("p", "Les modèles s'entraînent sur 80 % des contrats. Les 20 % restants forment le jeu de test."),
        ("d", "R² train", "Score sur les contrats d'entraînement. S'il est bien plus haut que le R² test, le modèle "
                          "a trop collé à ses exemples."),
        ("d", "R² test", "Score sur le jeu de test. 1 est parfait, 0 revient à toujours prédire la moyenne, et il "
                         "peut être négatif."),
        ("d", "R² CV", "Score de validation croisée, affiché quand l'optimisation est activée."),
        ("d", "MAE", "Erreur moyenne en euros."),
        ("d", "Err. méd.", "Erreur relative médiane : la moitié des prédictions font mieux, l'autre moitié moins bien."),
        ("d", "Sous-tarif", "Part des prédictions en dessous du montant exact. Un tarif trop bas fait perdre de "
                            "l'argent à l'assureur."),
        ("d", "Temps", "Durée de l'entraînement, recherche des réglages comprise."),
        ("p", "Avec moins de 20 contrats de test, un seul contrat extrême peut faire chuter le R². Il vaut mieux "
              "regarder l'erreur médiane."),
        ("h", "Optimisation par validation croisée"),
        ("p", "Les contrats d'entraînement sont coupés en 5 paquets. Pour chaque réglage possible, le modèle "
              "s'entraîne sur 4 paquets et il est noté sur le dernier, cinq fois de suite. Le réglage avec la "
              "meilleure moyenne est gardé. Pour les réserves, toutes les dates d'un même contrat restent dans le "
              "même paquet."),
        ("p", "Avec N = 200, compter une à deux minutes selon l'ordinateur."),
    ]),
    ("Limites", [
        ("d", "Primes pures", "Les frais et la marge de l'assureur ne sont pas comptés."),
        ("d", "Mortalité", "TGF05 est une table de femmes. Pour un homme, il faudrait la table TGH05."),
        ("d", "Paramètres", "Les modèles sont entraînés sur les valeurs proposées dans les listes. Une saisie "
                            "hors de ces listes reste possible, mais les modèles peuvent se tromper davantage. Le "
                            "calcul actuariel reste exact."),
        ("d", "Arrondis", "Les estimations des modèles, surtout HistGB et Random Forest, peuvent changer un peu entre "
                          "Windows, Mac et Linux, ou avec une autre version des bibliothèques Python. Les dernières "
                          "décimales ne sont pas arrondies pareil, et cela suffit parfois à changer un seuil dans un "
                          "arbre de décision. Le calcul actuariel donne le même montant partout."),
        ("d", "Petits jeux", "Avec quelques contrats seulement, les prédictions sont peu fiables."),
        ("d", "Usage", "Projet étudiant. Le montant de référence est toujours celui du calcul actuariel."),
    ]),
]


def image_formule(formule, k, taille=12):
    buf = io.BytesIO()
    math_to_image(formule, buf, prop=FontProperties(size=taille), dpi=96 * k, format="png", color=TEXTE)
    return tk.PhotoImage(data=buf.getvalue())


def fichier_accueil():
    dossier = Path.home() / "Library" / "Application Support" if SUR_MAC else Path.home()
    return Path(os.environ.get("APPDATA", dossier)) / "ActuarAI" / "accueil_vu.txt"


def premier_lancement():
    """Vrai une seule fois : un petit fichier garde la trace du premier lancement."""
    fichier = fichier_accueil()
    if fichier.exists():
        return False
    try:
        fichier.parent.mkdir(parents=True, exist_ok=True)
        fichier.write_text("accueil affiche", encoding="utf-8")
    except OSError:
        pass
    return True


def fenetre_accueil(app, k, ouvrir_guide):
    px = lambda v: int(round(v * k))
    fen = tk.Toplevel(app, bg=CARTE, padx=px(24), pady=px(20))
    fen.withdraw()
    fen.title("Bienvenue dans ActuarAI")
    fen.resizable(False, False)
    fen.transient(app)

    ttk.Label(fen, text="Bienvenue dans ActuarAI", font=gras(16),
              foreground=BLEU_NUIT).pack(anchor="w")
    ttk.Label(fen, text="Calcul du prix et des réserves d'une rente viagère.",
              style="Note.TLabel").pack(anchor="w", pady=(0, px(12)))
    etapes = [
        "Les modèles s'entraînent au démarrage. La barre à gauche montre l'avancement.",
        "Remplir le contrat dans la colonne de gauche, puis cliquer sur «\u00a0Calculer\u00a0».",
        "Comparer le calcul actuariel et les modèles dans l'onglet «\u00a0Primes et réserves\u00a0».",
        "Les formules et les scores sont expliqués dans l'onglet «\u00a0Guide\u00a0».",
    ]
    for num, texte in enumerate(etapes, start=1):
        ligne = ttk.Frame(fen)
        ligne.pack(fill=tk.X, pady=px(4))
        tk.Label(ligne, text=str(num), width=3, bg=ACCENT_CLAIR, fg=ACCENT_FONCE,
                 font=gras(10)).pack(side=tk.LEFT, anchor="n")
        ttk.Label(ligne, text=texte, wraplength=px(380)).pack(side=tk.LEFT, padx=(px(10), 0))

    def aller_au_guide():
        fen.destroy()
        ouvrir_guide()

    boutons = ttk.Frame(fen)
    boutons.pack(fill=tk.X, pady=(px(16), 0))
    ttk.Button(boutons, text="Commencer", command=fen.destroy).pack(side=tk.RIGHT)
    ttk.Button(boutons, text="Ouvrir le guide", command=aller_au_guide,
               style="Secondaire.TButton").pack(side=tk.RIGHT, padx=(0, px(8)))

    fen.update_idletasks()
    x = app.winfo_rootx() + (app.winfo_width() - fen.winfo_reqwidth()) // 2
    y = app.winfo_rooty() + (app.winfo_height() - fen.winfo_reqheight()) // 3
    fen.geometry(f"+{max(x, 0)}+{max(y, 0)}")
    fen.deiconify()
    fen.bind("<Escape>", lambda _e: fen.destroy())
    fen.bind("<Return>", lambda _e: fen.destroy())
    fen.grab_set()
    fen.focus_set()
    return fen


class Guide(ttk.Frame):
    def __init__(self, parent, k):
        super().__init__(parent)
        self.k = k
        self.images = []
        self.var_section = tk.StringVar(value=SECTIONS[0][0])

        menu = ttk.Frame(self)
        menu.pack(side=tk.LEFT, fill=tk.Y, padx=(0, int(16 * k)))
        for titre, _ in SECTIONS:
            ttk.Radiobutton(menu, text=titre, value=titre, variable=self.var_section, width=17,
                            command=self.afficher, style="Menu.Toolbutton").pack(fill=tk.X, pady=int(1 * k))

        scroll = ttk.Scrollbar(self, orient=tk.VERTICAL)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.texte = tk.Text(self, wrap="word", bg=CARTE, fg=TEXTE, relief="flat", highlightthickness=0,
                             font=police(10), padx=int(10 * k), cursor="arrow", width=40, height=10,
                             selectbackground=ACCENT_CLAIR, selectforeground=TEXTE,
                             yscrollcommand=scroll.set)
        self.texte.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll.configure(command=self.texte.yview)

        px = lambda v: int(round(v * k))
        t = self.texte
        t.tag_configure("titre", font=gras(16), foreground=BLEU_NUIT, spacing3=px(8))
        t.tag_configure("h", font=gras(11), foreground=ACCENT_FONCE, spacing1=px(12), spacing3=px(4))
        t.tag_configure("p", spacing2=px(3), spacing3=px(7), rmargin=px(20))
        t.tag_configure("d", spacing2=px(3), spacing3=px(6), lmargin2=px(170), rmargin=px(20), tabs=(px(170),))
        t.tag_configure("terme", font=gras(10))
        t.tag_configure("f", lmargin1=px(24), spacing1=px(4), spacing3=px(10))
        ttk.Button(menu, text="Revoir l'accueil", style="Secondaire.TButton",
                   command=lambda: fenetre_accueil(self.winfo_toplevel(), k, self.debut)).pack(
            side=tk.BOTTOM, fill=tk.X)
        self.afficher()

    def debut(self):
        self.var_section.set(SECTIONS[0][0])
        self.afficher()

    def afficher(self):
        titre = self.var_section.get()
        t = self.texte
        t.configure(state="normal")
        t.delete("1.0", tk.END)
        self.images = []
        t.insert(tk.END, titre + "\n", "titre")
        for bloc in dict(SECTIONS)[titre]:
            genre = bloc[0]
            if genre == "f":
                img = image_formule(bloc[1], self.k)
                self.images.append(img)
                debut = t.index("end-1c")
                t.image_create(tk.END, image=img)
                t.insert(tk.END, "\n")
                t.tag_add("f", debut, "end-1c")
            elif genre == "d":
                t.insert(tk.END, bloc[1] + "\t", ("d", "terme"))
                t.insert(tk.END, bloc[2] + "\n", "d")
            else:
                t.insert(tk.END, bloc[1] + "\n", genre)
        t.configure(state="disabled")
        t.yview_moveto(0)
