# StyleLens : améliorer le premier résultat

Le nouveau profil `stylelens_dino_v2` remplace la paire MobileNetV3 + ResNet18 par [DINOv2 Small](https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md). Il utilise des images de 168 px, 384 valeurs visuelles et 32 valeurs de couleur. PostgreSQL/pgvector conserve le classement par famille et par type. Si la couleur dominante est fiable et qu'aucun filtre couleur n'est activé, elle donne un léger avantage aux articles de cette famille de couleurs. Le filtre strict « Même couleur » reste disponible.

## Comparaison à catalogue égal

Même galerie de **986 vrais produits**. Profil et poids choisis sur 93 images de développement, puis comparaison finale sur une **nouvelle série de 96 photos** : ces photos n’étaient ni indexées ni utilisées pour choisir le poids de couleur. Mesures sans filtres manuels :

| Mesure | Profil précédent | DINOv2 + priorité couleur |
| --- | ---: | ---: |
| Type exact au premier résultat | 72/96 (75,0 %) | 82/96 (85,4 %) |
| Type **et** couleur exacte au premier résultat | 26/96 (27,1 %) | 32/96 (33,3 %) |
| Type exact dans les cinq premiers | 368/480 (76,7 %) | 409/480 (85,2 %) |
| Chaussures fermées avec sandales/tongs dans les cinq premiers | 1/24 | 1/24 |

La couleur est une estimation et le nouvel encodeur se trompe encore sur certaines photos. Les chiffres évaluent les étiquettes de type et de couleur du catalogue, pas la reconnaissance du modèle commercial exact.

## Lancer la démo

1. Copier `.env.top1.example` vers `.env.top1`.
2. Préparer les produits et les photos de démo avec `python -m pip install pyarrow`, puis `python demo/prepare.py --bulk --demo-only`.
3. Lancer `docker compose --env-file .env.top1 -p stylelens-top1 up -d --build`. Utiliser un projet Compose neuf : la base du profil précédent contient des vecteurs de 1 504 valeurs. Celle-ci attend **416**. Arrêter l’autre instance si elle occupe les mêmes ports. Au premier lancement, le téléchargement des poids de DINOv2 est nécessaire.
4. Après vérification de `http://localhost:18000/health` (modèle `stylelens_dino_v2`, dimension 416), lancer `python demo/load.py --top1`.
5. Ouvrir http://localhost:13000 et importer `ml/data/visual-demo/images/8103.jpg` (basket noire) ou `40621.jpg` (kurta verte), sans choisir de filtre.

Pour reproduire le calcul, utiliser `python demo/prepare.py --bulk` (sans `--demo-only`), puis installer les dépendances de `ml/requirements.txt` et lancer `python demo/evaluate_top1.py`. Le rapport brut est dans `demo/resultats-premier-resultat.json`. L’enregistrement a été réalisé avec les services natifs, sans Docker.

## Dépannage

| Symptôme | Vérification |
| --- | --- |
| Le port est déjà utilisé | Arrêter l’autre instance locale avant de démarrer le projet `stylelens-top1`. |
| Le service IA ne répond pas | Consulter `docker compose --env-file .env.top1 -p stylelens-top1 logs inference-service`. Au premier lancement, attendre le téléchargement des poids. |
| Le catalogue est vide | Vérifier que l’API est prête sur `http://localhost:18080/actuator/health`, puis exécuter `python demo/load.py --top1`. |
| La taille des vecteurs ne correspond pas | Confirmer que le service IA annonce 416 valeurs et que la base est celle du projet Compose `stylelens-top1`, pas celle d’un autre profil. |

Pour arrêter la démo sans supprimer le catalogue : `docker compose --env-file .env.top1 -p stylelens-top1 down`.
