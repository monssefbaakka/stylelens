# frontend — Interface (React + TypeScript)

Recherche par image : l'utilisateur dépose une photo, l'interface affiche les articles du catalogue les plus ressemblants, avec leur score de similarité, et permet d’affiner le premier résultat.

React 19 · TypeScript · Vite · Vitest + Testing Library · oxlint.

## Fonctionnalités

- dépôt d'image par glisser-déposer, sélection de fichier ou collage (Ctrl+V) ; vérification locale du format (JPEG, PNG, WebP) et de la taille (10 Mo) avant envoi ;
- aperçu de l'image envoyée, grille des résultats (photo, nom, type d'article, couleur, catégorie, similarité en %) ;
- filtres par catégorie, type d’article, rayon et famille de couleurs, et nombre de résultats (12, 24, 48) : la recherche est relancée, la requête précédente annulée ;
- « Mauvais type » : correction du type en gardant la photo sélectionnée ;
- « C’est le bon style » ou « Articles similaires » : recherche à partir du vecteur d’un article indexé, en conservant le filtre de couleur actif ;
- états de chargement (squelettes), d'erreur (message de l'API) et résultat vide ; thème clair / sombre selon le système ; mise en page mobile.

## Lancement

```bash
cd frontend
npm ci
npm run dev          # http://localhost:5173 ; /api et /images relayés vers catalog-api (VITE_API_TARGET, défaut http://localhost:8080)
npm test             # tests Vitest (API simulée)
npm run lint
npm run build        # vérification des types + build de production dans dist/
```

En production (`Dockerfile`), nginx sert `dist/` et relaie `/api` et `/images` vers `catalog-api:8080`, sur la même origine.

## Structure

```
src/
├── api.ts                    # client catalog-api (types, erreurs RFC 9457, validation locale)
├── App.tsx                   # état de la recherche, annulation des requêtes périmées
├── components/
│   ├── UploadZone.tsx        # glisser-déposer, sélection, collage
│   ├── CategoryFilter.tsx    # filtres par catégorie
│   └── ResultsGrid.tsx       # cartes produit, squelettes de chargement
├── labels.ts                 # libellés français, formats
└── index.css                 # thème (variables CSS clair / sombre)
```
