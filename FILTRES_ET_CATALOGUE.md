# StyleLens : filtres et galerie élargie

Cette version conserve l’encodeur visuel et le classement par type, et étend le catalogue PostgreSQL/pgvector de 131 à **986 vrais produits** issus de [Fashion Product Images (Small)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small).

## Filtres

- **Même couleur** utilise une estimation de la couleur dominante de la photo. Pour un produit déjà indexé, elle utilise la couleur du catalogue. On peut sélectionner une autre couleur. Si StyleLens hésite, il demande un choix au lieu d’afficher des résultats non filtrés.
- **Type d’article** est un filtre exact sur l’étiquette, par exemple « Baskets de sport ».
- **Rayon** applique la valeur catalogue choisie (Femme, Homme, Unisexe, etc.). StyleLens ne cherche pas à deviner le rayon à partir de la personne qui porte le produit.
- Les filtres se combinent. PostgreSQL applique les conditions avant la recherche vectorielle. Une teinte peut appartenir à une famille plus large, par exemple « bleu marine » à « bleu ». Une recherche stricte peut donc renvoyer moins d’articles ou aucun. Deux index de filtres sont créés par Flyway V2.

La couleur reste une estimation, particulièrement pour les photos multicolores ou mal éclairées. Le choix manuel existe pour ces cas. Les couleurs et types dépendent des étiquettes du catalogue.

## Comparaison sur 72 photos hors catalogue

Même encodeur et mêmes règles de classement, sans filtre manuel :

| Mesure | 131 produits | 986 produits |
| --- | ---: | ---: |
| Même type parmi les cinq premiers | 75,3 % (271/360) | 78,6 % (283/360) |
| Même type au rang 1 | 79,2 % (57/72) | 75,0 % (54/72) |
| Même type **et** même couleur au rang 1 | 25,0 % (18/72) | 30,6 % (22/72) |
| Requêtes de chaussures fermées avec des sandales/tongs dans le top 5 | 1/21 | 0/21 |

Le catalogue élargi améliore la liste proposée et la distinction chaussures fermées/sandales dans ce test, mais réduit le taux du même type en première position. Ces mesures ne sont pas une garantie sur toutes les images.

## Lancer la démo

Copier `.env.optimized.example` en `.env.optimized`. Pour télécharger les photos du catalogue et de la démo, privilégier le téléchargement groupé (environ 138 Mo, plus les quelques JPEG historiques nécessaires pour conserver les entrées exactes) :

```sh
python -m pip install pyarrow
python demo/prepare.py --bulk --demo-only
docker compose --env-file .env.optimized -p stylelens-optimized up -d --build
python demo/load.py
```

Attendre que les endpoints `http://localhost:18000/health` et `http://localhost:18080/actuator/health` soient prêts avant le chargement. Puis ouvrir http://localhost:13000 et envoyer `ml/data/visual-demo/images/34651.jpg`. Cocher « Même couleur », puis choisir « Baskets de sport » et « Femme ».

Sans `--bulk`, le script télécharge les images une par une. Si la première archive Parquet Hugging Face existe déjà sur le PC, utiliser `--parquet chemin/vers/0000.parquet` plutôt que `--bulk`. Le ZIP contient le manifeste et les scripts de préparation mais pas les photos tierces. Les vérifications de cette version ont tourné dans l’environnement cloud, sans Docker.

Résultats : `demo/resultats-catalogue.json`. Les contrôles en cours d’exécution sont résumés dans `demo/verification-filtres.json`.
