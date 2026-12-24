# ActuarAI

Projet de groupe IMAFA 2026-2027, Polytech Nice Sophia (MAM).

Le logiciel calcule le prix et les réserves d'une rente viagère temporaire différée, avec la table TGF05. On compare le calcul actuariel exact à cinq modèles de machine learning, entraînés sur un petit jeu de contrats (1 à 200) généré par le logiciel.

## Lancer le logiciel

```bash
pip install -r requirements.txt
python app.py
```

Pour créer l'exécutable Windows, lancer `build_exe.bat`. Le fichier `ActuarAI.exe` est créé dans le dossier `dist`.

La version Mac (puces M1 et suivantes) est construite par GitHub avec `ActuarAI_mac.spec` et se télécharge dans la partie Releases du dépôt. Comme l'application n'est pas signée, il faut taper `xattr -cr ActuarAI.app` dans le Terminal avant de l'ouvrir.

## Fichiers

- `actuariat.py` : table TGF05, primes, réserves et tirage des contrats
- `ml_models.py` : préparation des données, entraînement et scores des modèles
- `app.py` : interface
- `style.py` : couleurs et thème de l'interface
- `guide.py` : textes de l'onglet Guide
- `etude.py` : étude des modèles, résultats dans `etude_resultats/`
- `tests/` : tests, à lancer avec `python -m pytest`
- `rapport/` : rapport du projet

## Équipe

Amiel Metier, Tahitoa Senis, Nicolas Muratore, Lucas Diguet, Gabriel Ferré
