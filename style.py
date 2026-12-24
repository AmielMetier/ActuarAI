import ctypes
import sys
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import matplotlib

FOND = "#eef2f5"
CARTE = "#ffffff"
BORD = "#d5dde4"
TEXTE = "#1d2b36"
TEXTE_2 = "#5b6b78"
BLEU_NUIT = "#17324a"
ACCENT = "#1f6f8b"
ACCENT_FONCE = "#175669"
ACCENT_CLAIR = "#e1eff3"
ALERTE = "#8a4b00"
SUR_MAC = sys.platform == "darwin"
if sys.platform == "win32":
    POLICE = "Segoe UI"
elif SUR_MAC:
    POLICE = "Helvetica Neue"
else:
    POLICE = "Liberation Sans"

COULEURS_MODELES = {
    "KNN": "#f47230",
    "Ridge (Poly d=2)": "#6a4ce2",
    "Random Forest": "#00b894",
    "HistGB": "#257de0",
    "MLP": "#ee7fac",
}


def police(taille):
    # un Mac compte 72 points par pouce au lieu de 96, il faut donc agrandir le texte
    return (POLICE, round(taille * 96 / 72) if SUR_MAC else taille)


def gras(taille):
    # Segoe UI a une variante demi-grasse, ailleurs on prend le gras normal
    if sys.platform == "win32":
        return (POLICE + " Semibold", taille)
    return (*police(taille), "bold")


def activer_haute_resolution():
    # evite le texte flou quand Windows agrandit l'affichage
    if sys.platform == "win32":
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass


def chemin_icone():
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return base / "data" / "icone.ico"


def appliquer_style(root):
    """Applique le theme et renvoie le facteur d'echelle de l'ecran."""
    k = 1 if SUR_MAC else root.winfo_fpixels("1i") / 96
    px = lambda v: int(round(v * k))

    root.configure(bg=FOND)
    root.option_add("*TCombobox*Listbox.font", police(10))
    root.option_add("*TCombobox*Listbox.background", CARTE)
    root.option_add("*TCombobox*Listbox.foreground", TEXTE)
    root.option_add("*TCombobox*Listbox.selectBackground", ACCENT)
    root.option_add("*TCombobox*Listbox.selectForeground", "white")

    st = ttk.Style(root)
    st.theme_use("clam")
    st.configure(".", background=CARTE, foreground=TEXTE, font=police(10), bordercolor=BORD,
                 lightcolor=CARTE, darkcolor=CARTE, troughcolor=FOND, focuscolor=ACCENT)

    st.configure("Titre.TLabel", font=gras(11), foreground=BLEU_NUIT)
    st.configure("Note.TLabel", font=police(9), foreground=TEXTE_2)
    st.configure("Alerte.TLabel", font=police(9), foreground=ALERTE)
    st.configure("Chiffre.TLabel", font=gras(18), foreground=BLEU_NUIT)

    for nom in ("TCombobox", "TSpinbox"):
        st.configure(nom, fieldbackground=CARTE, background=CARTE, arrowcolor=TEXTE_2,
                     arrowsize=px(12), padding=(px(6), px(3)),
                     selectbackground=ACCENT_CLAIR, selectforeground=TEXTE)
        st.map(nom, bordercolor=[("focus", ACCENT)], lightcolor=[("focus", ACCENT)],
               fieldbackground=[("disabled", FOND)], foreground=[("disabled", TEXTE_2)],
               background=[("active", ACCENT_CLAIR)])

    st.configure("TButton", background=ACCENT, foreground="white", bordercolor=ACCENT,
                 lightcolor=ACCENT, darkcolor=ACCENT, font=gras(10),
                 padding=(px(10), px(6)))
    etats = [("disabled", "#a9b8c2"), ("active", ACCENT_FONCE)]
    st.map("TButton", background=etats, bordercolor=etats, lightcolor=etats, darkcolor=etats,
           foreground=[("disabled", "white")])

    st.configure("Secondaire.TButton", background=CARTE, foreground=ACCENT_FONCE, bordercolor=BORD,
                 lightcolor=CARTE, darkcolor=CARTE)
    clair = [("active", ACCENT_CLAIR)]
    st.map("Secondaire.TButton", background=clair, lightcolor=clair, darkcolor=clair,
           bordercolor=[("active", ACCENT)], foreground=[("disabled", TEXTE_2)])

    # boutons radio affiches comme des boutons cote a cote
    st.configure("Choix.Toolbutton", background=CARTE, foreground=TEXTE_2, bordercolor=BORD,
                 relief="solid", borderwidth=1, anchor="center", padding=(px(10), px(4)))
    st.map("Choix.Toolbutton",
           background=[("selected", ACCENT_CLAIR), ("active", FOND)],
           foreground=[("disabled", "#a9b8c2"), ("selected", ACCENT_FONCE)],
           bordercolor=[("selected", ACCENT)], relief=[("selected", "solid")])

    st.configure("Menu.Toolbutton", background=CARTE, foreground=TEXTE_2, relief="flat", borderwidth=0,
                 anchor="w", padding=(px(12), px(7)))
    st.map("Menu.Toolbutton",
           background=[("selected", ACCENT_CLAIR), ("active", FOND)],
           foreground=[("selected", ACCENT_FONCE)], relief=[("selected", "flat")])

    st.configure("TNotebook", background=FOND, borderwidth=0, tabmargins=(0, 0, 0, 0))
    st.configure("TNotebook.Tab", background=FOND, foreground=TEXTE_2, borderwidth=0,
                 bordercolor=FOND, lightcolor=FOND, padding=(px(16), px(7)))
    st.map("TNotebook.Tab",
           background=[("selected", CARTE), ("active", ACCENT_CLAIR)],
           foreground=[("selected", ACCENT_FONCE)],
           lightcolor=[("selected", CARTE)], bordercolor=[("selected", BORD)],
           font=[("selected", gras(10))],
           padding=[("selected", (px(16), px(7)))], expand=[("selected", (0, 0, 0, 0))])

    st.configure("Treeview", background=CARTE, fieldbackground=CARTE, rowheight=px(27), borderwidth=0)
    st.map("Treeview", background=[("selected", ACCENT_CLAIR)], foreground=[("selected", TEXTE)])
    st.configure("Treeview.Heading", background=FOND, foreground=TEXTE_2, relief="flat",
                 font=gras(9), padding=(px(7), px(5)))
    st.configure("Treeview.Cell", padding=(px(8), 0))
    st.map("Treeview.Heading", background=[("active", FOND)])

    st.configure("Horizontal.TProgressbar", background=ACCENT, troughcolor=FOND, bordercolor=FOND,
                 lightcolor=ACCENT, darkcolor=ACCENT, thickness=px(6))
    st.configure("Vertical.TScrollbar", background="#c3ced6", bordercolor=CARTE, troughcolor=CARTE, gripcount=0,
                 arrowcolor=TEXTE_2, arrowsize=px(12))

    matplotlib.rcParams.update({
        "font.family": [POLICE, "DejaVu Sans"],
        "font.size": 9,
        "mathtext.fontset": "cm",
        "text.color": TEXTE,
        "axes.edgecolor": BORD,
        "axes.labelcolor": TEXTE_2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 10,
        "axes.titlelocation": "left",
        "xtick.color": TEXTE_2,
        "ytick.color": TEXTE_2,
        "grid.color": "#e6ebef",
        "axes.axisbelow": True,
    })
    return k


def carte(parent, padding=12):
    return tk.Frame(parent, bg=CARTE, highlightbackground=BORD, highlightthickness=1,
                    padx=padding, pady=padding)
