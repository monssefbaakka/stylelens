![StyleLens : recherche visuelle de produits de mode](docs/assets/stylelens-banner.svg)

# StyleLens

**Retrouvez des vêtements, chaussures et accessoires à partir d’une photo.** StyleLens classe les articles d’un catalogue par ressemblance visuelle. Si le premier résultat vous plaît, utilisez-le comme nouvelle référence. Si le type est incorrect, corrigez-le sans téléverser de nouveau la photo.

[Essayer la démo](#démarrage-rapide) · [Comprendre l’architecture](docs/architecture.md) · [Consulter l’évaluation](TESTS_ETENDUS.md)

## Ce que fait l’application

| Action | Résultat |
| --- | --- |
| **Importer une photo** | Le catalogue propose des articles visuellement proches. Formats : JPEG, PNG et WebP, jusqu’à 10 Mo. |
| **Choisir « Mauvais type »** | Relance la recherche avec la photo initiale et le type demandé. Le rayon et la couleur restent actifs. |
| **Choisir « C’est le bon style »** | Prend le premier article comme référence, sans nouvel appel au modèle, et conserve le filtre de couleur actif. |
| **Affiner les résultats** | Filtre par catégorie, type, rayon ou famille de couleurs. La couleur peut être détectée ou choisie manuellement. |

## Catalogue étendu

Le profil optionnel à **3 438 articles** porte le bon type au premier résultat de **83,9 % à 87,9 %** sur 800 photos distinctes. Il améliore notamment les chaussures décontractées, de **22 à 30 bonnes réponses sur 50**. La couleur exacte ne progresse pas sur ce test. [Installation et résultats détaillés](ACCURACY.md).

## Démarrage rapide

Prérequis : **Docker avec Compose**, **Python 3.12** et une connexion Internet pour télécharger les photos, les images Docker et les poids du modèle. Utilisez les commandes depuis la racine du dépôt.

```bash
git clone https://github.com/MohamedMBG/stylelens.git
cd stylelens
cp .env.top1.example .env.top1
python -m pip install pyarrow
python demo/prepare.py --bulk --demo-only
docker compose --env-file .env.top1 -p stylelens-top1 up -d --build
```

Sur Windows PowerShell, remplacez `cp .env.top1.example .env.top1` par `Copy-Item .env.top1.example .env.top1`.

1. Attendez que [le service IA](http://localhost:18000/health) indique `stylelens_dino_v2` et une dimension de **416**, et que [l’API catalogue](http://localhost:18080/actuator/health) indique `UP`.
2. Exécutez `python demo/load.py --top1` pour indexer les **986 articles**. Le premier import calcule leurs vecteurs et peut prendre quelques minutes sur CPU.
3. Ouvrez [l’interface](http://localhost:13000) et importez par exemple `ml/data/visual-demo/images/8103.jpg` (basket noire).

Le nom du projet Compose isole la base des profils plus anciens, dont les vecteurs peuvent avoir une autre dimension. Cette configuration est prévue pour une **démo locale**. Voir [les détails et le dépannage](PREMIER_RESULTAT.md).

## Architecture

```mermaid
flowchart LR
    UI["React · TypeScript"] -->|"Photo ou article de référence + filtres"| API["Spring Boot · Java 21"]
    API -->|"Image à encoder"| ML["FastAPI · PyTorch · DINOv2"]
    ML -->|"Vecteur + couleur estimée"| API
    API -->|"Voisins et filtres"| DB[("PostgreSQL · pgvector")]
    DB -->|"Produits candidats"| API
    API -->|"Résultats classés"| UI
```

Le profil de démo combine **384 valeurs visuelles DINOv2 Small** et **32 valeurs de couleur**. L’API récupère les candidats par similarité cosinus avec l’index HNSW, puis affine leur ordre à partir du type et, selon le profil, de la couleur. Le modèle de démo est **préentraîné, sans fine-tuning**. Le pipeline expérimental d’entraînement est distinct.

## Résultats du catalogue compact

Même catalogue de **986 produits**, **600 photos de test non indexées**, 12 types et aucun filtre manuel. Le profil précédent associe MobileNetV3 et ResNet18.

| Indicateur | Profil précédent | DINOv2 + couleur |
| --- | ---: | ---: |
| Type exact au premier résultat | 76,8 % (461/600) | **83,7 % (502/600)** |
| Type et couleur exacte au premier résultat | 31,8 % (191/600) | **35,7 % (214/600)** |
| Chaussures fermées avec sandale ou tong dans les cinq premiers | 8/150 | **1/150** |

Ces scores évaluent les **étiquettes du catalogue**, pas l’identification du produit exact. Les chaussures décontractées restent un point faible : **27/50** bons types en première position, contre **32/50** avec le profil précédent. Les corrections manuelles ne sont pas comptées dans ces scores.

[Protocole et reproduction](TESTS_ETENDUS.md) · [Résultats bruts par type](demo/extended-results.json)

## Contribuer

- [frontend/](frontend/) : interface de recherche et tests React.
- [catalog-api/](catalog-api/) : endpoints Spring Boot, filtres SQL et classement.
- [inference-service/](inference-service/) : API d’inférence et estimation de couleur.
- [ml/](ml/) : modèles, traitement d’images et pipeline expérimental.
- [demo/](demo/) : données reproductibles, import et scripts d’évaluation.

Voir [les commandes de vérification](CONTRIBUTING.md) et [la documentation de l’API](catalog-api/README.md).

**Projet académique de deep learning :** Mohamed Baghdad et Monssef Baakka. [Dépôt d’origine](https://github.com/monssefbaakka/stylelens) · [Source des données](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small). Les photos et les poids du modèle ne sont pas inclus dans le dépôt.
