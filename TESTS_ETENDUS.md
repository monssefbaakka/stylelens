# StyleLens : 600 photos de test supplémentaires

Le profil installé n’a pas été modifié après cette mesure. Les deux profils ont recherché dans les **986 mêmes produits**. Les 600 requêtes proviennent de la seconde partition de [Fashion Product Images (Small)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small), à raison de 50 images pour chacun de 12 types. Les identifiants, noms de produit normalisés et images identiques déjà utilisés ont été exclus avant le tirage. Aucun filtre manuel n’a été appliqué.

| Mesure | Ancien profil | DINOv2 + couleur |
| --- | ---: | ---: |
| Bon type au rang 1 | 461/600 (76,8 %) | **502/600 (83,7 %)** |
| Bon type et couleur exacte au rang 1 | 191/600 (31,8 %) | **214/600 (35,7 %)** |
| Articles du bon type dans le top 5 | 2 301/3 000 (76,7 %) | **2 537/3 000 (84,6 %)** |
| Photos de chaussures fermées avec une sandale ou une tong dans le top 5 | 8/150 | **1/150** |

Le gain sur le type au rang 1 est de **+6,8 points**. L’intervalle apparié par bootstrap sur cet échantillon est d’environ **+3,3 à +10,2 points à 95 %**. Le gain avec type et couleur exacte est de **+3,8 points** (intervalle **+0,2 à +7,5**). Ces mesures portent sur les étiquettes du jeu et un échantillon équilibré ; elles ne mesurent ni le SKU exact ni la qualité sur toutes les photos réelles. Le détail par type est dans `demo/extended-results.json`. Une régression à surveiller : les chaussures décontractées passent de **32/50 à 27/50** au premier résultat.

## Reproduire l’évaluation

Préparer d’abord la galerie : `python demo/prepare.py --bulk --demo-only`. Installer les dépendances de `ml/requirements.txt` et `pyarrow`. Télécharger la [seconde partition Parquet du miroir](https://huggingface.co/datasets/hgjun/fashion-product-images-small/resolve/refs%2Fconvert%2Fparquet/default/train/0001.parquet) à un emplacement local, puis lancer :

```sh
python demo/benchmark_extended.py --holdout-parquet /chemin/vers/0001.parquet
```

Le script vérifie les empreintes du manifeste, calcule les vecteurs de la galerie si aucun cache n’est fourni et compare les deux profils. Les photos tierces ne sont pas distribuées dans le ZIP.

## Tests de non-régression

- **Python** : 70 tests réussis, 3 ignorés car ils demandent une base spécifique à la suite Python. Nouveaux cas pour les couleurs ambiguës, les rapports d’image et les bordures.
- **Java** : 8 tests ciblés réussis sur le classement et la validation des filtres.
- **Frontend** : 18 tests réussis, dont quatre vérifications d’affinage (correction du type, conservation de la couleur automatique ou manuelle, fermeture au clavier). Les deux actions ont aussi été vérifiées dans un navigateur avec le catalogue de 986 articles.
- **API réelle** : 11 vérifications du parcours et des erreurs, et comparaison avec la référence sur 60 requêtes tirées de cette série (les 60 listes sont identiques). Ce sous-ensemble n’est pas ajouté aux 600.

Pour rejouer les contrats API, démarrer [la version DINOv2](PREMIER_RESULTAT.md), installer `requests` et Pillow, puis lancer :

```sh
python demo/live_regression.py
```

Après extraction des photos de test, ajouter `--cases demo/extended-api-cases.json` pour rejouer aussi les 60 comparaisons.
