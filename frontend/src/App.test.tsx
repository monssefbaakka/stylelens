import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import App from './App'
import type { SearchItem, SearchResponse } from './api'

const sneaker: SearchItem = {
  id: 42, name: 'White Sneaker', gender: 'Men', masterCategory: 'Footwear', subCategory: 'Shoes',
  articleType: 'Casual Shoes', baseColour: 'White', imageUrl: '/images/42.jpg', score: 0.9312,
}
const tee: SearchItem = {
  id: 7, name: 'Red Tee', gender: 'Women', masterCategory: 'Apparel', subCategory: 'Topwear',
  articleType: 'Tshirts', baseColour: 'Red', imageUrl: '/images/7.jpg', score: 0.71,
}

function searchResponse(results: SearchItem[], productId: number | null = null): SearchResponse {
  return { results, query: { category: null, k: 12, productId }, timings: { embeddingMs: 30, searchMs: 4, totalMs: 36 } }
}

function json(body: unknown, status = 200) {
  return Promise.resolve(new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } }))
}

let fetchMock: ReturnType<typeof vi.fn>

beforeEach(() => {
  fetchMock = vi.fn((input: RequestInfo | URL) => {
    const url = String(input)
    if (url === '/api/categories') {
      return json([{ name: 'Apparel', count: 21000 }, { name: 'Footwear', count: 9000 }])
    }
    if (url.startsWith('/api/products/42/similar')) return json(searchResponse([tee], 42))
    if (url.startsWith('/api/search')) return json(searchResponse([sneaker, tee]))
    return json({ detail: 'inconnu' }, 404)
  })
  vi.spyOn(globalThis, 'fetch').mockImplementation(fetchMock as typeof fetch)
})

const photo = () => new File(['img'], 'photo.jpg', { type: 'image/jpeg' })

describe('App', () => {
  it('searches by uploaded image and shows ranked results with scores', async () => {
    const user = userEvent.setup()
    render(<App />)

    await user.upload(screen.getByTestId('file-input'), photo())

    const grid = await screen.findByRole('list', { name: 'Articles similaires' })
    const cards = within(grid).getAllByRole('listitem')
    expect(cards).toHaveLength(2)
    expect(within(cards[0]).getByRole('heading')).toHaveTextContent('White Sneaker')
    expect(within(cards[0]).getByText('93 %')).toBeInTheDocument()
    expect(within(cards[0]).getByRole('img')).toHaveAttribute('src', '/images/42.jpg')
    expect(screen.getByText(/2 résultats · 36 ms/)).toBeInTheDocument()
    expect(screen.getByAltText('Votre image')).toHaveAttribute('src', 'blob:preview')
  })

  it('re-runs the search when a category is selected', async () => {
    const user = userEvent.setup()
    render(<App />)
    await user.upload(screen.getByTestId('file-input'), photo())
    await screen.findByRole('list', { name: 'Articles similaires' })

    await user.click(screen.getByRole('button', { name: /Chaussures/ }))

    expect(screen.getByRole('button', { name: /Chaussures/ })).toHaveAttribute('aria-pressed', 'true')
    await screen.findByRole('heading', { name: 'Chaussures' })
    const lastSearch = fetchMock.mock.calls.map((c) => String(c[0])).filter((u) => u.startsWith('/api/search')).at(-1)
    expect(lastSearch).toBe('/api/search?category=Footwear&k=12')
  })

  it('finds items similar to a result without re-uploading', async () => {
    const user = userEvent.setup()
    render(<App />)
    await user.upload(screen.getByTestId('file-input'), photo())
    await screen.findByRole('list', { name: 'Articles similaires' })

    await user.click(screen.getByRole('button', { name: 'C’est le bon style' }))

    expect(await screen.findByText(/Similaires à/)).toHaveTextContent('White Sneaker')
    expect(await screen.findByRole('heading', { name: /Red Tee/ })).toBeInTheDocument()
    expect(fetchMock.mock.calls.some((c) => String(c[0]) === '/api/products/42/similar?k=12')).toBe(true)
  })

  it('rejects unsupported files before calling the API', async () => {
    const user = userEvent.setup({ applyAccept: false })
    render(<App />)
    await user.upload(screen.getByTestId('file-input'), new File(['gif'], 'a.gif', { type: 'image/gif' }))

    expect(await screen.findByRole('alert')).toHaveTextContent(/Format non accepté/)
    expect(fetchMock.mock.calls.some((c) => String(c[0]).startsWith('/api/search'))).toBe(false)
  })

  it('shows the API error message', async () => {
    fetchMock.mockImplementation((input: RequestInfo | URL) =>
      String(input) === '/api/categories'
        ? json([])
        : json({ title: 'Service IA indisponible', detail: 'Service IA injoignable. Réessayer dans quelques instants.' }, 503))
    const user = userEvent.setup()
    render(<App />)
    await user.upload(screen.getByTestId('file-input'), photo())

    expect(await screen.findByRole('alert')).toHaveTextContent('Service IA injoignable')
  })
})

describe('First match refinement', () => {
  const shirt: SearchItem = { ...tee, id: 24, name: 'Yellow Shirt', articleType: 'Shirts', baseColour: 'Yellow' }

  beforeEach(() => {
    const fallback = fetchMock.getMockImplementation() as (input: RequestInfo | URL) => Promise<Response>
    fetchMock.mockImplementation((input: RequestInfo | URL) => {
      const url = new URL(String(input), 'http://localhost')
      const colour = url.searchParams.get('colour')
      if (url.pathname === '/api/filters') return json({ articleTypes: ['Shirts', 'Tshirts'], genders: ['Women'] })
      if (url.pathname === '/api/products/24/similar') return json(searchResponse([shirt], 24))
      if (url.pathname === '/api/search') {
        const result = searchResponse(url.searchParams.get('articleType') === 'Shirts' ? [shirt] : [tee])
        if (colour) result.query.colourFamily = colour === 'auto' ? 'yellow' : colour
        return json(result)
      }
      return fallback(input)
    })
  })

  it('corrects the first result type with the same image and keeps the colour and rayon', async () => {
    const user = userEvent.setup()
    render(<App />)
    const image = photo()
    await user.upload(screen.getByTestId('file-input'), image)
    await screen.findByText('Premier résultat : T-shirts')
    await user.click(screen.getByRole('checkbox', { name: 'Même couleur' }))
    await screen.findByText(/détectée automatiquement/)
    await user.click(screen.getByText('Type d’article et rayon'))
    await user.selectOptions(screen.getByRole('combobox', { name: 'Rayon' }), 'Women')
    await user.click(await screen.findByRole('button', { name: 'Mauvais type' }))
    const picker = screen.getByRole('combobox', { name: 'Type attendu' })
    expect(picker).toHaveFocus()
    expect(within(picker).queryByRole('option', { name: 'T-shirts' })).not.toBeInTheDocument()
    await user.selectOptions(picker, 'Shirts')
    await user.click(screen.getByRole('button', { name: 'Appliquer le type' }))
    expect(await screen.findByText('Premier résultat : Chemises')).toBeInTheDocument()
    expect(screen.getByAltText('Votre image')).toHaveAttribute('src', 'blob:preview')
    expect(screen.getByRole('combobox', { name: 'Type d’article' })).toHaveValue('Shirts')
    const corrected = fetchMock.mock.calls.find(([url]) => url === '/api/search?k=12&colour=auto&articleType=Shirts&gender=Women')
    expect(corrected?.[1].body.get('image')).toBe(image)
  })

  it.each([['auto', 'yellow'], ['green', 'green']])('keeps the chosen colour when following the right style (%s)', async (choice, expected) => {
    const user = userEvent.setup()
    render(<App />)
    await user.upload(screen.getByTestId('file-input'), photo())
    await screen.findByText('Premier résultat : T-shirts')
    await user.click(screen.getByRole('checkbox', { name: 'Même couleur' }))
    if (choice !== 'auto') await user.selectOptions(screen.getByRole('combobox', { name: 'Couleur recherchée' }), choice)
    await user.click(await screen.findByRole('button', { name: 'Mauvais type' }))
    await user.selectOptions(screen.getByRole('combobox', { name: 'Type attendu' }), 'Shirts')
    await user.click(screen.getByRole('button', { name: 'Appliquer le type' }))
    await user.click(await screen.findByRole('button', { name: 'C’est le bon style' }))
    expect(await screen.findByText(/Similaires à/)).toHaveTextContent('Yellow Shirt')
    expect(screen.getByRole('combobox', { name: 'Couleur recherchée' })).toHaveValue(expected)
    expect(fetchMock.mock.calls.some(([url]) => url === `/api/products/24/similar?k=12&colour=${expected}&articleType=Shirts`)).toBe(true)
  })

  it('closes the picker with Escape without running another search', async () => {
    const user = userEvent.setup()
    render(<App />)
    await user.upload(screen.getByTestId('file-input'), photo())
    const button = await screen.findByRole('button', { name: 'Mauvais type' })
    await user.click(button)
    await user.keyboard('{Escape}')
    expect(button).toHaveFocus()
    expect(screen.queryByRole('combobox', { name: 'Type attendu' })).not.toBeInTheDocument()
    expect(fetchMock.mock.calls.filter(([url]) => String(url).startsWith('/api/search'))).toHaveLength(1)
  })
})
