# ActuarAI

Logiciel qui calcule le prix et les reserves d'une rente viagere temporaire et differee (table **TGF05**) de deux facons : par les formules actuarielles exactes et par apprentissage automatique (sur 1 a 200 contrats generes a la volee).

Projet de groupe, Polytech Nice Sophia, MAM parcours IMAFA, 2026-2027.

## Lancer le logiciel

Depuis les sources :

```bash
pip install -r requirements.txt
python app.py
```

Ou directement avec l'executable Windows genere dans `dist/ActuarAI.exe`.

## Construire l'executable Windows

```bat
build_exe.bat
```

## Contenu du projet

- `app.py` : interface graphique Tkinter (5 onglets : Primes et reserves, Detail du calcul, Scores des modeles, Jeu de donnees, Guide), entrainement non bloquant
- `style.py` : couleurs, polices et theme de l'interface
- `guide.py` : textes et formules de l'onglet Guide
- `actuariat.py` : lecture de la table TGF05, primes, reserves prospectives, recurrence de Fouret et generation du dataset (`1996-2025`, `m <= m' + n`, sans doublon)
- `ml_models.py` : 5 modeles (KNN, Ridge polynomial d=2, Random Forest, HistGB, MLP) en deux modes :
  - **Normal (brut)** : parametres bruts, sans formule financiere ni transformation
  - **Actuariel** : primes divisees par leur valeur sans mortalite puis passees au `log` (zero prime negative), reserves divisees par `A`, valeurs financieres sans mortalite pour les reserves
  - validation croisee optionnelle (`GridSearchCV`, `GroupKFold` sur `contract_id` pour les reserves)
- `etude.py` : script d'etude complet (statistiques du dataset, comparaison Normal vs Actuariel, reference sans mortalite, validation croisee, courbes d'apprentissage, trajectoires de reserves)
- `tests/test_actuariat.py` : tests unitaires (TGF05, recurrence de Fouret, contraintes, pipeline ML)
- `data/TGH-TGF-05.xlsx` : table officielle TGH-TGF 05 (feuille `TGF`)
- `ActuarAI.spec` et `build_exe.bat` : packaging PyInstaller

## Lancer les tests et l'etude

```bash
python -m pytest -v
python etude.py
```

Les tableaux CSV et graphiques PNG de l'etude sont enregistres dans `etude_resultats/`.

## Equipe

Amiel Metier, Tahitoa Senis, Nicolas Muratore, Lucas Diguet, Gabriel Ferre
