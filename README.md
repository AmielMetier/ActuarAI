# ActuarAI

Logiciel qui calcule le prix et les réserves d'une rente viagère temporaire différée de deux façons : avec la formule actuarielle (table TGF05) et avec du machine learning entraîné sur 200 contrats au plus.

Projet de groupe, Polytech Nice Sophia, MAM parcours IMAFA, 2026-2027. Version actuelle : draft du 15 décembre 2026.

## Lancer le logiciel

```
pip install -r requirements.txt
python app.py
```

La fenêtre met quelques secondes à s'ouvrir.

## Fichiers

- `app.py` : interface (tkinter)
- `actuariat.py` : lecture de TGF05, primes, réserves et tirage des contrats
- `ml_models.py` : KNN, Ridge polynomial et HistGB, en mode naïf ou actuariel
- `data/` : table TGH-TGF 05
- `presentation/` : diapos du draft

## Prévu pour janvier

- validation croisée et réglage des paramètres
- Random Forest et réseau de neurones
- courbes d'apprentissage et étude du dataset
- exécutable, rapport et guide utilisateur

## Équipe

Amiel Metier, Tahitoa Senis, Nicolas Muratore, Lucas Diguet, Gabriel Ferré
