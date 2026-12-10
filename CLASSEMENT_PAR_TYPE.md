# StyleLens : classement par type, puis par ressemblance

L’ancienne recherche renvoyait directement les voisins du vecteur. Une sandale pouvait ainsi remonter pour une basket à cause de sa forme ou de sa couleur. La nouvelle recherche :

1. Demande jusqu’à 60 candidats à PostgreSQL/pgvector, sans modifier les embeddings existants.
2. Compare les types de plusieurs voisins. Chaussures fermées, sandales/tongs et autres chaussures sont des familles distinctes.
3. Lorsque plusieurs voisins confirment une famille avec un écart suffisant, exclut les familles incompatibles au lieu de compléter la liste avec de mauvais résultats. Elle conserve plusieurs familles en cas de doute. À l’intérieur de la liste, une préférence supplémentaire peut remonter le type d’article précis.
4. Pour « Articles similaires », utilise le type connu de l’article de référence. Un filtre explicite dans l’interface reste prioritaire.

Le pourcentage sur chaque carte représente la similarité visuelle du vecteur, pas une probabilité que le produit soit le bon. Le classement peut placer un produit du type pertinent devant un produit visuellement proche.

## Test comparatif historique (131 produits)

La version actuelle étend la galerie à 986 produits : [mesures et filtres](FILTRES_ET_CATALOGUE.md).

Mêmes 131 produits, mêmes vecteurs, mêmes **72 photos inédites**, sans filtre manuel. Cette série est distincte des ensembles ayant servi à choisir les seuils. Les identifiants, noms normalisés et empreintes des photos de référence ne recouvrent pas la série finale. L’échantillon inclut 37 requêtes de chaussures, dont 21 photos de chaussures fermées.

| Indicateur | Similarité seule | Classement par type |
| --- | ---: | ---: |
| Même type parmi les cinq premiers | 223/360 (61,9 %) | 271/360 (75,3 %) |
| Même type au rang 1 | 56/72 (77,8 %) | 57/72 (79,2 %) |
| Même type et même couleur au rang 1 | 18/72 | 18/72 |
| Chaussures fermées avec sandales/tongs dans les cinq premiers | 9/21 | 1/21 |

Le cas restant n’est pas masqué : le système peut se tromper sur la famille. Le gain principal concerne la composition du top cinq, pas la couleur ni le premier résultat. Les images proviennent de Fashion Product Images (Small) et la petite galerie ne permet pas de conclure à une performance générale.

## Démonstration

Suis [le guide d’installation](DEMO_OPTIMISEE.md). Avec `python demo/prepare.py --demo-only`, utilise `34651.jpg` (basket noire) puis `5606.jpg` (sandale), sous `ml/data/visual-demo/images/`, sans activer de filtre. Ces photos ne font pas partie de la galerie. Pour reproduire le benchmark, télécharge toutes les photos avec `python demo/prepare.py`, installe les dépendances de `ml/requirements.txt`, puis lance `python demo/evaluate_ranking.py`.

Les tests Java couvrent l’exclusion, l’ambiguïté et la recherche par article connu. Les cinq premiers résultats de l’API reproduisent la référence pour les 72 requêtes. Les résultats bruts sont dans `demo/resultats-classement.json` et `demo/verification-api.json`.

L’interface française affiche la photo recherchée, le rang et le type de chaque suggestion, et conserve les filtres sur mobile.
