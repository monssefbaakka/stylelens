# Contribuer à StyleLens

1. Lancer [la démo locale](README.md#démarrage-rapide) et vérifier le comportement à modifier.
2. Faire la modification sur une branche dédiée. Pour une mise à jour du classement, conserver un exemple avant/après et séparer les résultats automatiques des corrections manuelles.
3. Exécuter les vérifications pertinentes, puis ouvrir une pull request avec les commandes et leur résultat.

## Vérifications locales

Exécuter les commandes depuis la racine du dépôt :

```bash
npm --prefix frontend ci
npm --prefix frontend run lint
npm --prefix frontend test
npm --prefix frontend run build
```

Node.js **24** correspond à l’image utilisée par le [Dockerfile du frontend](frontend/Dockerfile).

| Composant | Commande | Prérequis |
| --- | --- | --- |
| API Java | `./mvnw clean test` depuis `catalog-api/` (`mvnw.cmd clean test` depuis une invite Windows) | Java 21 ; Docker requis pour les tests Testcontainers |
| ML | `python -m pytest` depuis `ml/` | Environnement Python et dépendances de `ml/requirements.txt` ; certains tests exigent une base de test |
| Inference | `python -m pytest` depuis `inference-service/` | [Service IA](inference-service/README.md) configuré, PyTorch et module `stylelens` disponibles |
| API réelle | `python demo/live_regression.py` depuis la racine | [Démo démarrée et catalogue chargé](README.md#démarrage-rapide), `requests` et Pillow |

N’ajoutez ni secrets, ni poids téléchargés, ni copies du jeu de photos. Documentez tout nouveau jeu d’évaluation et conservez les manifestes et les résultats nécessaires à la reproduction.
