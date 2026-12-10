import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  getCategories, getFacets, searchByImage, searchSimilar, validateImage,
  type Category, type CatalogueFacets, type SearchItem, type SearchResponse,
} from './api'
import { CategoryFilter } from './components/CategoryFilter'
import { ResultsGrid } from './components/ResultsGrid'
import { UploadZone } from './components/UploadZone'
import { articleLabel, categoryLabel, COLOURS, formatMs, genderLabel } from './labels'

/** Requête en cours : une photo envoyée, ou un produit du catalogue (« articles similaires »). */
type Query =
  | { kind: 'image'; file: File; previewUrl: string }
  | { kind: 'product'; product: SearchItem }

/** Une recherche = requête + filtres ; le résultat affiché doit correspondre à la recherche courante. */
interface Search {
  query: Query
  category: string | null
  k: number
  colour: string | null
  articleType: string | null
  gender: string | null
}

interface Outcome {
  search: Search
  response?: SearchResponse
  error?: string
}

const K_OPTIONS = [12, 24, 48]

export default function App() {
  const [query, setQuery] = useState<Query | null>(null)
  const [category, setCategory] = useState<string | null>(null)
  const [colour, setColour] = useState<string | null>(null)
  const [articleType, setArticleType] = useState<string | null>(null)
  const [gender, setGender] = useState<string | null>(null)
  const [facets, setFacets] = useState<CatalogueFacets>({ articleTypes: [], genders: [] })
  const [k, setK] = useState(K_OPTIONS[0])
  const [categories, setCategories] = useState<Category[]>([])
  const [outcome, setOutcome] = useState<Outcome | null>(null)
  const [uploadError, setUploadError] = useState<string | null>(null)
  const [pickerSearch, setPickerSearch] = useState<Search | null>(null)
  const resultsHeading = useRef<HTMLHeadingElement>(null)
  const wrongTypeButton = useRef<HTMLButtonElement>(null)
  const expectedType = useRef<HTMLSelectElement>(null)

  useEffect(() => {
    const controller = new AbortController()
    getFacets(controller.signal).then(setFacets).catch(() => {})
    getCategories(controller.signal).then(setCategories).catch(() => setCategories([]))
    return () => controller.abort()
  }, [])

  const search = useMemo<Search | null>(() => (query ? { query, category, k, colour, articleType, gender } : null), [query, category, k, colour, articleType, gender])

  const showTypePicker = search !== null && pickerSearch === search

  useEffect(() => {
    if (showTypePicker) expectedType.current?.focus()
  }, [showTypePicker])

  // Nouvelle recherche à chaque changement de requête, de catégorie ou de nombre de résultats ;
  // la précédente est annulée pour ne jamais afficher une réponse périmée.
  useEffect(() => {
    if (!search) return
    const controller = new AbortController()
    const options = {
      category: search.category, k: search.k, colour: search.colour,
      articleType: search.articleType, gender: search.gender,
    }
    const pending = search.query.kind === 'image'
      ? searchByImage(search.query.file, options, controller.signal)
      : searchSimilar(search.query.product.id, options, controller.signal)
    pending
      .then((response) => { if (!controller.signal.aborted) setOutcome({ search, response }) })
      .catch((e: unknown) => {
        if (controller.signal.aborted) return
        setOutcome({ search, error: e instanceof Error ? e.message : 'Erreur inattendue' })
      })
    return () => controller.abort()
  }, [search])

  // Libère l'aperçu de l'image précédente.
  useEffect(() => {
    return () => {
      if (query?.kind === 'image') URL.revokeObjectURL(query.previewUrl)
    }
  }, [query])

  const onFile = useCallback((file: File) => {
    const invalid = validateImage(file)
    setUploadError(invalid)
    if (!invalid) {
      setColour(previous => previous === null ? null : 'auto')
      setQuery({ kind: 'image', file, previewUrl: URL.createObjectURL(file) })
    }
  }, [])

  const current = outcome?.search === search ? outcome : null
  const loading = search !== null && current === null
  const response = current?.response ?? null
  const error = uploadError ?? current?.error ?? null
  const results = response?.results ?? []
  const first = results[0]

  function onSimilar(product: SearchItem) {
    setUploadError(null)
    // Conserve la couleur de la recherche initiale, pas celle du nouvel article de référence.
    if (colour === 'auto' && response?.query.colourFamily) setColour(response.query.colourFamily)
    setQuery({ kind: 'product', product })
    resultsHeading.current?.focus()
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }

  return (
    <div className="app">
      <header className="header">
        <a className="brand" href="/" aria-label="StyleLens, accueil">
          <svg viewBox="0 0 32 32" aria-hidden="true">
            <circle cx="14" cy="14" r="7" fill="none" stroke="currentColor" strokeWidth="3" />
            <path d="M19.5 19.5 25 25" stroke="currentColor" strokeWidth="3.5" strokeLinecap="round" />
          </svg>
          StyleLens
        </a>
        <p className="header__tagline">Recherche visuelle de mode</p>
      </header>

      {!query ? (
        <main className="landing">
          <div className="landing__intro">
            <p className="eyebrow">RECHERCHE PAR IMAGE</p>
            <h1>Une photo.<br /><em>Des articles similaires.</em></h1>
            <p>Importez une photo. StyleLens cherche dans le catalogue les articles qui se rapprochent de son type, de sa forme et de sa couleur.</p>
          </div>
          <div className="landing__drop">
            <UploadZone onFile={onFile} />
            {error && <p className="alert" role="alert">{error}</p>}
          </div>
        </main>
      ) : (
        <main className="layout">
          <aside className="panel" aria-label="Votre recherche">
            <p className="eyebrow panel__label">VOTRE RECHERCHE</p>
            <figure className="query">
              <img
                src={query.kind === 'image' ? query.previewUrl : query.product.imageUrl}
                alt={query.kind === 'image' ? 'Votre image' : query.product.name}
              />
              <figcaption>
                {query.kind === 'image' ? 'Votre image' : <>Similaires à <strong>{query.product.name}</strong></>}
              </figcaption>
            </figure>
            <UploadZone onFile={onFile} compact />
            <CategoryFilter categories={categories} value={category} onChange={setCategory} />
            <section className="refinements" aria-label="Affiner la recherche">
              <label className="colour-toggle">
                <input type="checkbox" checked={colour !== null}
                  onChange={e => setColour(e.target.checked ? 'auto' : null)} />
                <span>Même couleur</span>
              </label>
              {colour !== null && (
                <label className="field">
                  <span>Couleur recherchée</span>
                  <select aria-label="Couleur recherchée" value={colour} onChange={e => setColour(e.target.value)}>
                    <option value="auto">{query.kind === 'image' ? 'D’après la photo' : 'D’après l’article'}</option>
                    {Object.entries(COLOURS).map(([key, label]) => <option key={key} value={key}>{label}</option>)}
                  </select>
                </label>
              )}
              {(facets.articleTypes.length > 0 || facets.genders.length > 0) && (
                <details className="advanced">
                  <summary>Type d’article et rayon</summary>
                  <label className="field">
                    <span>Type d’article</span>
                    <select aria-label="Type d’article" value={articleType ?? ''} onChange={e => setArticleType(e.target.value || null)}>
                      <option value="">Tous les types</option>
                      {facets.articleTypes.map(name => <option key={name} value={name}>{articleLabel(name)}</option>)}
                    </select>
                  </label>
                  <label className="field">
                    <span>Rayon</span>
                    <select aria-label="Rayon" value={gender ?? ''} onChange={e => setGender(e.target.value || null)}>
                      <option value="">Tous les rayons</option>
                      {facets.genders.map(name => <option key={name} value={name}>{genderLabel(name)}</option>)}
                    </select>
                  </label>
                </details>
              )}
              <label className="field">
              <span>Résultats</span>
              <select value={k} onChange={e => setK(Number(e.target.value))}>
                {K_OPTIONS.map((n) => <option key={n} value={n}>{n}</option>)}
              </select>
              </label>
            </section>
          </aside>

          <section className="results" aria-live="polite">
            <div className="results__head">
              <div>
                <p className="eyebrow">RÉSULTATS DE VOTRE RECHERCHE</p>
                <h2 ref={resultsHeading} tabIndex={-1}>
                  {articleType ? articleLabel(articleType) : category ? categoryLabel(category) : 'Tous les articles'}
                </h2>
              </div>
              {response && (
                <p className="results__meta">
                  {results.length} résultat{results.length > 1 ? 's' : ''} · {formatMs(response.timings.totalMs)}
                </p>
              )}
            </div>
            {error && <p className="alert" role="alert">{error}</p>}
            {response && results.length > 0 && (
              <p className="results__note"><strong>Classés par type et ressemblance.</strong> Le score sur chaque photo mesure la ressemblance visuelle.</p>
            )}
            {response?.query.colourFamily && (
              <p className="results__note"><strong>Couleur filtrée :</strong> {COLOURS[response.query.colourFamily]}
                {colour === 'auto' ? ' (détectée automatiquement)' : ''}</p>
            )}
            {response?.query.needsColour && (
              <p className="alert" role="status">Couleur incertaine. Choisissez-la dans « Couleur recherchée » ou désactivez « Même couleur ».</p>
            )}
            {response && results.length === 0 && !response.query.needsColour && (
              <p className="empty">Aucun article ne correspond aux filtres. Modifiez un filtre pour élargir la recherche.</p>
            )}
            {first && (
              <section className="match-refine" aria-label="Affiner le premier résultat">
                <p><strong>Premier résultat : {articleLabel(first.articleType)}</strong>{' '}
                  <span>Utilisez ce résultat pour affiner la recherche.</span>
                </p>
                <div className="match-refine__actions">
                  {facets.articleTypes.some(type => type !== first.articleType) && (
                    <button ref={wrongTypeButton} type="button" className="button button--ghost"
                      aria-expanded={showTypePicker} aria-controls={showTypePicker ? 'type-picker' : undefined}
                      onClick={() => setPickerSearch(showTypePicker ? null : search)}>Mauvais type</button>
                  )}
                  <button type="button" className="button" onClick={() => onSimilar(first)}>C’est le bon style</button>
                </div>
                {showTypePicker && (
                  <form id="type-picker" className="match-refine__picker"
                    onSubmit={event => {
                      event.preventDefault()
                      const type = new FormData(event.currentTarget).get('correctType')
                      if (typeof type !== 'string' || type === first.articleType || !facets.articleTypes.includes(type)) return
                      setCategory(null)
                      setArticleType(type)
                      resultsHeading.current?.focus()
                    }}
                    onKeyDown={event => {
                      if (event.key === 'Escape') {
                        setPickerSearch(null)
                        wrongTypeButton.current?.focus()
                      }
                    }}>
                    <label className="field">
                      <span>Type attendu</span>
                      <select ref={expectedType} name="correctType" defaultValue="" required>
                        <option value="" disabled>Choisissez un type</option>
                        {facets.articleTypes.filter(type => type !== first.articleType)
                          .map(type => <option key={type} value={type}>{articleLabel(type)}</option>)}
                      </select>
                    </label>
                    <button type="submit" className="button">Appliquer le type</button>
                    {category && <small>Le type choisi remplace la catégorie actuelle.</small>}
                  </form>
                )}
              </section>
            )}
            <ResultsGrid items={results} loading={loading}
              placeholders={k} onSimilar={onSimilar} />
          </section>
        </main>
      )}
    </div>
  )
}
