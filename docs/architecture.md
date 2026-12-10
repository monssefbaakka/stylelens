# Architecture de StyleLens

[Retour à l’accueil](../README.md)

## Services

| Composant | Responsabilité |
| --- | --- |
| React / TypeScript | Upload, aperçu, filtres et correction du premier résultat. |
| Spring Boot / Java 21 | Valide la requête, demande un embedding si nécessaire, interroge le catalogue et classe les résultats. |
| FastAPI / PyTorch | Prétraite la photo, produit son embedding et estime sa famille de couleurs. |
| PostgreSQL / pgvector | Stocke les produits, leurs attributs et leurs vecteurs. L’index HNSW accélère la recherche de voisins. |

## Parcours d’une recherche par photo

1. React envoie la photo à `POST /api/search`. Les filtres optionnels sont `category`, `articleType`, `gender` et `colour`. `k` indique le nombre maximal de résultats demandé.
2. Spring Boot transfère la photo à `POST /embed` dans le service IA. Le profil DINOv2 de démo travaille avec une image redimensionnée en conservant ses proportions, sur une surface carrée de 168 pixels. Il combine l’embedding visuel du modèle avec un histogramme de couleurs.
3. PostgreSQL recherche les candidats par distance cosinus, sous les contraintes SQL demandées. Spring Boot affine l’ordre selon le type de produit et le profil de recherche. Le classement final peut donc différer de l’ordre des scores visuels.
4. L’API renvoie les produits, les scores et les durées. Un score mesure une **similarité visuelle**, pas la probabilité d’un résultat correct.

## Affinage sans nouvelle sélection de fichier

| Action dans l’interface | Effet |
| --- | --- |
| **Mauvais type** | Réutilise le fichier déjà sélectionné et relance `POST /api/search` avec le type choisi. Le type remplace le filtre de catégorie, et le rayon et la couleur sont conservés. |
| **C’est le bon style** | Appelle `GET /api/products/{id}/similar`. Le vecteur du produit est déjà indexé ; aucun calcul d’embedding n’est nécessaire. Le produit de référence n’apparaît pas dans les alternatives. |

Si le filtre « Même couleur » est actif et que la couleur ne peut pas être détectée, l’interface demande une couleur manuelle plutôt que de retirer le filtre.

## Compatibilité du modèle et du catalogue

L’encodeur, son prétraitement et la dimension pgvector doivent correspondre aux vecteurs indexés. Le profil `stylelens_dino_v2` attend **416 dimensions** (384 visuelles, 32 pour la couleur). Utilisez un volume PostgreSQL distinct pour un profil incompatible. L’API refuse les dimensions différentes et signale dans les journaux un écart entre les métadonnées du modèle et celles du catalogue.

La démo utilise **DINOv2 Small préentraîné**, sans réentraînement. Le [pipeline ML](../ml/README.md) fournit aussi une voie expérimentale avec ResNet50, projection et perte CosFace. Les [résultats à 600 photos](../TESTS_ETENDUS.md) portent sur la démo, pas sur ce pipeline expérimental.

Docker Compose fournit les quatre services décrits. Redis et Kafka ne sont pas nécessaires et ne sont pas implémentés dans cette version.
