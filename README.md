# ActuarAI

Projet de groupe IMAFA 2026-2027, Polytech Nice Sophia (MAM).

Le logiciel calcule le prix et les réserves d'une rente viagère temporaire différée, avec la table TGF05. On compare le calcul actuariel exact à cinq modèles de machine learning, entraînés sur un petit jeu de contrats (1 à 200) généré par le logiciel.

## Lancer le logiciel

```bash
pip install -r requirements.txt
python app.py
```

Sans Python, on peut télécharger l'application dans la partie [Releases](https://github.com/AmielMetier/ActuarAI/releases) du dépôt :

- Windows : télécharger `ActuarAI.exe` et double-cliquer dessus. Si Windows affiche un avertissement, cliquer sur « Informations complémentaires », puis « Exécuter quand même ».
- Mac (puces M1 et suivantes) : ouvrir le `.dmg` et glisser ActuarAI dans Applications. À la première ouverture, macOS bloque l'application car elle n'est pas enregistrée chez Apple. Les étapes pour l'autoriser sont affichées dans la fenêtre du `.dmg`.
- Linux : `tar xzf ActuarAI_Linux.tar.gz`, puis `./ActuarAI`.

Pour recréer l'exécutable Windows soi-même, lancer `build_exe.bat`. Le fichier est créé dans le dossier `dist`.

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
