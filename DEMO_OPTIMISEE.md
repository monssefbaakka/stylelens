# StyleLens : recherche visuelle optimisée

Le profil `stylelens_visual_v1` combine deux encodeurs ImageNet et une signature de couleur calculée sur la photo :

| Bloc | Poids dans le score | Dimensions |
| --- | ---: | ---: |
| MobileNetV3 Large | 36 % | 960 |
| ResNet18 | 54 % | 512 |
| Couleur, avec plus de poids au centre | 10 % | 32 |

Chaque bloc est normalisé. La concaténation pondérée permet à PostgreSQL de calculer le score avec une seule distance cosinus. Le même code produit les vecteurs de la galerie et ceux des requêtes. Le profil n'utilise ni étiquettes du produit recherché ni fine-tuning. Les anciens modèles du projet restent utilisables dans leurs propres bases.

## Refaire la démo avec Docker

Prérequis : Docker avec Compose, Python 3.10+, et une connexion pour les photos et les poids. Exécuter depuis la racine du projet. Sur Windows, remplacer `python3` par `py -3` si nécessaire.

1. Copier `.env.optimized.example` vers `.env.optimized`. Ces ports et ce projet Compose sont séparés de la configuration habituelle.
2. Préparer les photos :

   ```sh
   python3 demo/prepare.py --demo-only
   ```

   Les photos originales ne sont pas dans le ZIP. Le script télécharge et vérifie les fichiers du [jeu Fashion Product Images (Small)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small) via le [miroir Hugging Face](https://huggingface.co/datasets/hgjun/fashion-product-images-small). Si tu as déjà extrait le jeu, tu peux passer `--images-dir chemin/vers/images`. Le manifeste indique les identifiants, les empreintes SHA-256 et la séparation des ensembles.
3. Lancer les services :

   ```sh
   docker compose --env-file .env.optimized -p stylelens-optimized up -d --build
   ```

   Attendre que http://localhost:18000/health indique `stylelens_visual_v1` et `dim: 1504`, et que http://localhost:18080/actuator/health soit disponible. Le premier démarrage peut télécharger les poids.
4. Charger la galerie dans PostgreSQL :

   ```sh
   python3 demo/load.py
   ```

5. Ouvrir http://localhost:13000. Tester les photos `ml/data/visual-demo/images/27284.jpg` (kurta marron) ou `ml/data/visual-demo/images/17411.jpg` (basket blanche). Ces fichiers sont des requêtes de test, jamais insérées dans la galerie. Ces deux cas illustrent le profil visuel. Pour les exemples et chiffres du classement par type actuel, voir [CLASSEMENT_PAR_TYPE.md](CLASSEMENT_PAR_TYPE.md).

Pour arrêter le projet sans perdre la galerie : `docker compose --env-file .env.optimized -p stylelens-optimized down`. Ne pas réutiliser une base qui contient les anciens vecteurs à 960 ou 512 dimensions.

## Vérification de la pertinence

Échantillon de **276 produits** : 131 dans la galerie, 93 réservés au développement (47 + 46) et 52 nouvelles requêtes réservées à l'évaluation finale après le choix des poids. Séparation par identifiant et nom normalisé, avec exclusion des images strictement identiques. Pertinence basée sur les étiquettes du jeu : type exact et, lorsque la galerie a au moins un article correspondant, couleur exacte (34 requêtes sur 52).

| Mesure finale | MobileNetV3 seul | Profil visuel |
| --- | ---: | ---: |
| Même type parmi les cinq premiers | 61,5 % | 62,7 % |
| Même type au premier résultat | 69,2 % | 69,2 % |
| Même type et même couleur parmi les cinq premiers | 25,3 % | 26,5 % |
| Même type et même couleur au premier résultat | 26,5 % | 35,3 % |

Les photos à basse résolution, la présence de personnes sur les images et la petite galerie limitent la généralisation. Le profil est plus coûteux que MobileNetV3 seul et n'améliore pas chaque requête. Ces pourcentages mesurent un échantillon, pas une garantie de qualité ni la vitesse de l'index HNSW.

Ce tableau mesure le profil visuel avant le classement par type. La vérification de l’API actuelle se trouve dans [CLASSEMENT_PAR_TYPE.md](CLASSEMENT_PAR_TYPE.md).

Les valeurs complètes figurent dans `demo/resultats.json`. Pour reproduire le calcul, télécharger toutes les photos sans `--demo-only`, puis installer les dépendances de `ml/` :

```sh
cd ml
python -m pip install -r requirements.txt
python ../demo/evaluate.py
```

La démonstration MP4 a été enregistrée sur une exécution native de React, Spring Boot, FastAPI/PyTorch et PostgreSQL/pgvector. Docker n'était pas disponible sur la machine d'enregistrement.
