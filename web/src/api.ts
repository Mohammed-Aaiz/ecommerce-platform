export interface Variant {
  size: string
  stock: number
  shoulder_max: number | null
  hip_max: number | null
}

export const communities = ['All', 'Muslim', 'Hindu', 'Christian', 'Sikh', 'Buddhist', 'South Asian', 'Middle Eastern'] as const
export type Community = typeof communities[number]
export type Language = 'en' | 'hi'
export interface Account {
  name: string
  email: string
  community: Community
  language: Language
  seller_name: string | null
}
export interface Festival {
  title: Record<Language, string>
  community: Community
  tag: string
  start: string
  end: string
  discount: number
  status: 'active' | 'upcoming' | 'ended'
}
export interface Product {
  id: string
  name: string
  community: string
  category: string
  price: number
  rating: number
  tags: string[]
  image: string | null
  try_on: boolean
  has_size_chart: boolean
  variants: Variant[]
  seller: { name: string; communities: Community[] } | null
  offer: { discount: number; original_price: number; tag: string } | null
}

export interface CartItem {
  product_id: string
  name: string
  image: string | null
  price: number
  quantity: number
  size: string
  stock: number
}

export interface Cart {
  items: CartItem[]
  count: number
  total: number
}

export type FitPreference = 'close' | 'regular' | 'relaxed'

export interface FitResult {
  size: string | null
  shoulder_cm: number
  hip_cm: number
  fit: FitPreference
  chart_type: 'illustrative'
}

export interface Preview {
  product_id: string
  original: string
  preview: string
  refined_preview: string | null
  fit: FitResult | null
}

export interface Recommendation {
  product: Product
  reasons: string[]
}

export interface Receipt {
  id: string
  count: number
  total: number
  items: Pick<CartItem, 'name' | 'product_id' | 'size' | 'price' | 'quantity'>[]
}

export const money = new Intl.NumberFormat('en-IN', {
  currency: 'INR', style: 'currency', maximumFractionDigits: 0,
}).format

export const label = (value: string) => value.replaceAll('_', ' ').replace(/^./, text => text.toUpperCase())

const apiOrigin = (import.meta.env.VITE_API_ORIGIN || '').replace(/\/$/, '')
export const assetUrl = (path: string) => path.startsWith('/') ? apiOrigin + path : path
export const saveAccountToken = (token?: string) => {
  if (token) sessionStorage.setItem('vw-account-token', token)
  else sessionStorage.removeItem('vw-account-token')
}

export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers)
  if (apiOrigin) {
    headers.set('X-VirtualWear-Client', 'native')
    const account = sessionStorage.getItem('vw-account-token')
    const shopper = localStorage.getItem('vw-shopper-token')
    if (account) headers.set('Authorization', `Bearer ${account}`)
    if (shopper) headers.set('X-Shopper-Session', shopper)
  }
  const response = await fetch(`${apiOrigin}/api${path}`, { ...init, headers })
  const token = response.headers.get('X-Shopper-Session')
  if (apiOrigin && token) localStorage.setItem('vw-shopper-token', token)
  if (!response.ok) {
    const body = await response.json().catch(() => ({}))
    const detail = body.detail
    throw new Error(typeof detail === 'string' ? detail : 'Check your entries and try again.')
  }
  return response.json()
}

export const json = (method: string, data: object): RequestInit => ({
  method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data),
})

export const message = (error: unknown) => error instanceof Error ? error.message : 'Something went wrong.'
