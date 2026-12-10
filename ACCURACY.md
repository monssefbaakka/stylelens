# StyleLens : élargir le catalogue pour mieux identifier le type

Le profil **Catalogue étendu** garde le même encodeur DINOv2 et le même algorithme de classement, mais passe de **986 à 3 438 articles**. Les 2 452 ajouts augmentent le nombre d’exemples par type et diversifient les couleurs. Le catalogue compact ne contenait aucune chemise étiquetée « Yellow » ; le catalogue étendu en contient dix.

## Résultats sur 800 nouvelles photos

Les deux variantes ont traité les **mêmes 800 photos**, sans filtre ni correction manuelle. Les requêtes proviennent de la seconde partition du jeu *Fashion Product Images (Small)*. Le catalogue élargi est issu de la première partition. Les identifiants, noms normalisés et images identiques déjà utilisés ont été exclus lors de la préparation du lot de test. Le test couvre **17 types** ; deux types ont moins de 50 exemples.

| Indicateur | 986 articles | 3 438 articles |
| --- | ---: | ---: |
| Type exact au rang 1 | 671/800 (83,9 %) | **703/800 (87,9 %)** |
| Chaussures décontractées au rang 1 | 22/50 (44 %) | **30/50 (60 %)** |
| Chemises au rang 1 | 39/50 (78 %) | **45/50 (90 %)** |
| Articles du bon type parmi les cinq premiers | 3 402/4 000 (85,1 %) | **3 520/4 000 (88,0 %)** |
| Type **et** couleur exacte au rang 1 | **267/800 (33,4 %)** | 262/800 (32,8 %) |
| Chaussures fermées avec sandales/tongs dans le top 5 | **0/120** | 1/120 |

Le gain observé sur le type au rang 1 est de **4 points** (intervalle apparié par bootstrap à 95 % : **+1,75 à +6,25 points**). Pour le type et la couleur exacte, le résultat n’établit pas de gain ; l’intervalle va de **−3,88 à +2,62 points**. Le filtre de couleur reste disponible et travaille par famille, pas par nuance exacte. Voir les [résultats par type](demo/expanded-results.json). Les chiffres concernent les étiquettes du jeu de données et ne mesurent pas la reconnaissance d’une référence commerciale exacte.

## Lancer la démo étendue

Depuis la racine, avec Docker Compose et Python 3.12 :

```bash
cp .env.expanded.example .env.expanded
python -m pip install pyarrow
python demo/prepare.py --expanded --bulk --demo-only
docker compose --env-file .env.expanded -p stylelens-expanded up -d --build
```

Sur PowerShell, utilisez `Copy-Item .env.expanded.example .env.expanded`. Le profil compact utilise les mêmes ports : arrêtez son projet Compose avant de lancer le profil étendu. Attendez que [le service IA](http://localhost:18000/health) annonce `stylelens_dino_v2` et 416 dimensions et que [l’API](http://localhost:18080/actuator/health) soit prête.

Exécutez ensuite `python demo/load.py --expanded` et ouvrez [StyleLens](http://localhost:13000). Prévoyez un premier import plus long que pour le catalogue compact. Le projet Compose distinct garde les deux bases séparées.

## Rejouer le benchmark

1. Préparer le catalogue étendu, puis installer les dépendances de `ml/requirements.txt` dans un environnement Python.
2. Télécharger la [seconde partition Parquet](https://huggingface.co/datasets/hgjun/fashion-product-images-small/resolve/refs%2Fconvert%2Fparquet/default/train/0001.parquet).
3. Lancer `python demo/benchmark_expanded.py --holdout-parquet /chemin/vers/0001.parquet`.

Le script vérifie les empreintes des images, réutilise le même modèle pour les deux catalogues et applique le même classement. Il mesure les résultats de la recherche exacte sur les candidats ; la vérification du service réel avec pgvector est décrite dans [les résultats API](demo/expanded-api-results.json). Les photos et poids ne sont pas inclus dans l’archive.
