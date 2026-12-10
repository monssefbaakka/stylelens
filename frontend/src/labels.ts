// Libellés français des catégories du jeu de données (valeurs de masterCategory).
const CATEGORY_LABELS: Record<string, string> = {
  Apparel: 'Vêtements',
  Footwear: 'Chaussures',
  Accessories: 'Accessoires',
}

export function categoryLabel(name: string): string {
  return CATEGORY_LABELS[name] ?? name
}

export function formatScore(score: number): string {
  return `${Math.round(Math.max(0, Math.min(1, score)) * 100)} %`
}

export function formatMs(ms: number): string {
  return ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`
}

const ARTICLE_LABELS: Record<string, string> = {
  'Sports Shoes': 'Baskets de sport', 'Casual Shoes': 'Chaussures de ville',
  'Formal Shoes': 'Chaussures habillées', Sandals: 'Sandales', 'Flip Flops': 'Tongs',
  Boots: 'Bottes', Tshirts: 'T-shirts', Shirts: 'Chemises', Tops: 'Hauts',
  Kurtas: 'Kurtas', Jeans: 'Jeans', Watches: 'Montres', Handbags: 'Sacs à main',
}

export function articleLabel(type: string) {
  return ARTICLE_LABELS[type] ?? type
}

export const COLOURS: Record<string, string> = {
  black: 'Noir', white: 'Blanc', grey: 'Gris', blue: 'Bleu', green: 'Vert', red: 'Rouge',
  pink: 'Rose', purple: 'Violet', brown: 'Marron', beige: 'Beige', yellow: 'Jaune',
  orange: 'Orange', multi: 'Multicolore',
}
const GENDERS: Record<string, string> = {
  Men: 'Homme', Women: 'Femme', Boys: 'Garçon', Girls: 'Fille', Unisex: 'Unisexe',
}
export const genderLabel = (value: string) => GENDERS[value] ?? value
