import { ArrowDown, ArrowLeft, ArrowRight, ArrowUpRight, BadgeCheck, Camera, Check, ChevronRight, Minus, Plus, Search, ShoppingBag, Sparkles, Star, UserRound, X } from 'lucide-react'
import { StrictMode, useEffect, useRef, useState } from 'react'
import type { FormEvent, ReactNode } from 'react'
import { createRoot } from 'react-dom/client'
import { assetUrl, communities, json, label, message, money, request } from './api'
import type { Account, Cart, Community, Festival, Language, Product, Receipt, Recommendation } from './api'
import { AccountPanel, ReviewerPanel } from './account'
import { FittingRoom, SizeChart } from './fitting'
import { LanguageContext, useText } from './language'
import './styles.css'

const categoryNames: Record<string, string> = {
  all: 'All pieces', top: 'Tops', kurta: 'Kurtas', dress: 'Dresses', abaya: 'Abayas',
  bottom: 'Bottoms', headwear: 'Headwear', accessory: 'Accessories', saree: 'Sarees',
}
const campaignDate = {
  en: new Intl.DateTimeFormat('en-IN', { day: 'numeric', month: 'short', timeZone: 'UTC' }),
  hi: new Intl.DateTimeFormat('hi-IN', { day: 'numeric', month: 'short', timeZone: 'UTC' }),
}

function readCommunity(): Community {
  const stored = sessionStorage.getItem('virtualwear-community')
  return communities.find(value => value === stored) ?? 'All'
}
type Panel = 'product' | 'fitting' | 'bag' | 'checkout' | 'receipt' | 'account' | 'reviewer'
const emptyCart: Cart = { count: 0, total: 0, items: [] }

function FestivalLinks({ festivals, language, onSelect }: {
  festivals: Festival[]; language: Language; onSelect: (tag: string) => void
}) {
  const t = useText()
  if (!festivals.length) return null
  return <div className="festival-edits" aria-label={t('Festival collections')}>
    {festivals.map(festival => {
      const active = festival.status === 'active'
      const date = campaignDate[language].format(new Date(active ? festival.end : festival.start))
      const details = active ? `${festival.discount}% ${t('off')} · ${t('Ends')} ${date}` : `${t('Starts')} ${date}`
      return <a key={festival.tag} href="#shop" onClick={() => onSelect(festival.tag)}>
        <span>{festival.title[language]}<small>{festival.status === 'ended' ? t('Collection only') : details}</small></span>
        <ArrowUpRight size={14} />
      </a>
    })}
  </div>
}

function Dialog({ title, close, children, className = '' }: {
  title: string; close: () => void; children: ReactNode; className?: string
}) {
  const t = useText()
  const element = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const dialog = element.current
    dialog?.showModal()
    return () => { dialog?.close() }
  }, [])

  return <dialog className={`dialog ${className}`} ref={element} aria-label={title}
    onCancel={event => { event.preventDefault(); close() }}
    onClick={event => { if (event.target === event.currentTarget) close() }}>
    <div className="dialog-inner">
      <header className="dialog-head"><h2>{title}</h2><button className="icon-button" aria-label={t("Close dialog")} onClick={close}><X size={22} /></button></header>
      {children}
    </div>
  </dialog>
}

function SellerBadge({ product, community }: { product: Product; community: Community }) {
  const t = useText()
  if (!product.seller) return null
  const scopes = product.seller.communities.filter(scope => community === 'All' || community === scope)
  return scopes.length > 0 && <p className="seller-badge"><BadgeCheck size={16} /> {t('Verified seller')} · {product.seller.name} · {scopes.map(t).join(', ')}</p>
}

function ProductPrice({ product }: { product: Product }) {
  return <>{money(product.price)} {product.offer && <del className="list-price">{money(product.offer.original_price)}</del>}</>
}

function ProductCard({ product, onOpen, reasons, community }: {
  product: Product; onOpen: (product: Product) => void; reasons?: string[]; community: Community
}) {
  const t = useText()
  return <article className="product-card">
    <button className={`product-image ${product.image === '/garments/kurta.jpg' ? 'on-model' : ''}`} aria-label={`View ${product.name}`} onClick={() => onOpen(product)}>
      {product.image ? <img src={assetUrl(product.image)} alt={product.name} loading="lazy" /> :
        <span className="product-placeholder">{t(categoryNames[product.category] ?? label(product.category))}</span>}
      {product.try_on && <span className="try-badge"><ScanMark /> {t("Try-on")}</span>}
    </button>
    <div className="product-info">
      <div>
        <p className="product-type">{t(categoryNames[product.category] ?? label(product.category))}</p>
        <button onClick={() => onOpen(product)} className="product-title">{product.name}</button>
      </div>
      <span className="product-price"><ProductPrice product={product} /></span>
    </div>
    {reasons?.length ? <p className="product-reason">{reasons[0]}</p> : null}
    <SellerBadge product={product} community={community} />
  </article>
}

function ScanMark() {
  return <Camera size={13} strokeWidth={1.7} aria-hidden="true" />
}

function ProductDetails({ product, initialSize, onAdd, onTry, busy, error, community }: {
  product: Product; initialSize: string; onAdd: (size: string) => void; onTry: () => void; busy: boolean; error: string; community: Community
}) {
  const t = useText()
  const [size, setSize] = useState(initialSize)
  const [detailCrop, setDetailCrop] = useState(false)
  const selected = product.variants.find(variant => variant.size === size)
  return <div className="detail-grid">
    {product.image ? <div className="detail-gallery">
      <div className="detail-image-window"><img className={`detail-image ${product.image === '/garments/kurta.jpg' ? 'on-model' : ''} ${detailCrop ? 'detail-crop' : ''}`} src={assetUrl(product.image)} alt={detailCrop ? `${product.name} detail crop` : product.name} /></div>
      <div className="filter-pills" aria-label="Product image views">
        <button aria-pressed={!detailCrop} onClick={() => setDetailCrop(false)}>{t("Full view")}</button>
        <button aria-pressed={detailCrop} onClick={() => setDetailCrop(true)}>{t("Detail crop")}</button>
      </div>
    </div> : <div className="detail-image product-placeholder">{label(product.category)}</div>}
    <div className="detail-copy">
      <p className="product-type">{label(product.category)}{product.community !== 'All' && ` · ${t(product.community)}`}</p>
      <h3>{product.name}</h3>
      <p className="detail-price"><ProductPrice product={product} /> <span><Star size={14} /> {product.rating.toFixed(1)}</span></p>
      <p className="product-type">{t('Product code')} · {product.id}</p>
      <SellerBadge product={product} community={community} />
      {product.tags.length > 0 && <div className="tags">{product.tags.slice(0, 6).map(tag => <span key={tag}>{label(tag)}</span>)}</div>}
      {product.variants.length > 0 ? <>
        <fieldset className="variant-group">
          <legend>{t("Choose size")}</legend>
          {product.variants.map(variant => (
            <button type="button" key={variant.size} aria-pressed={size === variant.size}
              disabled={variant.stock === 0 || busy} onClick={() => setSize(variant.size)}>{t(variant.size)}</button>
          ))}
        </fieldset>
        {selected?.stock === 0 && <p className="muted">{t("This size is sold out. Choose another size.")}</p>}
        <div className="detail-actions">
          <button className="button solid" disabled={!selected?.stock || busy} onClick={() => onAdd(size)}><ShoppingBag size={17} /> {t(busy ? 'Adding…' : 'Add to bag')}</button>
          {product.try_on && <button className="button outline" onClick={onTry}><Camera size={17} /> {t("Try it on")}</button>}
        </div>
        {product.has_size_chart && <SizeChart product={product} />}
      </> : <>
        {product.try_on && <button className="button outline" onClick={onTry}><Camera size={17} /> {t("Try it on")}</button>}
        <p className="muted">{t("This piece is available to browse.")}</p>
      </>}
      {error && <p className="error" role="alert">{error}</p>}
    </div>
  </div>
}

function Bag({ cart, busy, onQuantity, onCheckout, onShop }: {
  cart: Cart; busy: boolean; onQuantity: (id: string, size: string, qty: number) => void
  onCheckout: () => void; onShop: () => void
}) {
  const t = useText()
  if (cart.items.length === 0) {
    return <div className="empty-state"><ShoppingBag size={34} /><h3>{t("Your bag is empty")}</h3><button className="button solid" onClick={onShop}>{t("Explore the collection")}</button></div>
  }
  return <>
    <ul className="bag-items">{cart.items.map(item => (
      <li key={`${item.product_id}-${item.size}`}>
        {item.image && <img src={assetUrl(item.image)} alt="" />}
        <div className="bag-item-copy"><strong>{item.name}</strong><p>{t("Size")} {t(item.size)} · {money(item.price)}</p>
          <div className="quantity">
            <button aria-label={`Decrease ${item.name} quantity`} disabled={busy} onClick={() => onQuantity(item.product_id, item.size, item.quantity - 1)}><Minus size={14} /></button>
            <output aria-label={`${item.name} quantity`}>{item.quantity}</output>
            <button aria-label={`Increase ${item.name} quantity`} disabled={busy || item.quantity >= Math.min(5, item.stock)} onClick={() => onQuantity(item.product_id, item.size, item.quantity + 1)}><Plus size={14} /></button>
          </div>
        </div>
        <div className="bag-item-end"><strong>{money(item.price * item.quantity)}</strong>
          <button className="text-action" disabled={busy} onClick={() => onQuantity(item.product_id, item.size, 0)}>{t("Remove")}</button>
        </div>
      </li>
    ))}</ul>
    <div className="bag-total"><span>{t("Subtotal")}</span><strong>{money(cart.total)}</strong></div>
    <button className="button solid wide" disabled={busy} onClick={onCheckout}>{t('Checkout')} <ArrowRight size={18} /></button>
  </>
}

function Checkout({ cart, busy, onSubmit, onBack }: {
  cart: Cart; busy: boolean; onSubmit: (values: FormData) => void; onBack: () => void
}) {
  const t = useText()
  return <form className="checkout-form" onSubmit={event => {
    event.preventDefault()
    onSubmit(new FormData(event.currentTarget))
  }}>
    <button type="button" className="text-action" onClick={onBack} disabled={busy}><ArrowLeft size={16} /> {t("Back to bag")}</button>
    <div className="form-row">
      <label>{t("Full name")}<input name="name" autoComplete="name" minLength={2} maxLength={100} required /></label>
      <label>{t("Email")}<input name="email" type="email" autoComplete="email" maxLength={150} required /></label>
    </div>
    <label>{t("Street address")}<input name="address" autoComplete="street-address" minLength={8} maxLength={250} required /></label>
    <div className="form-row">
      <label>{t("City")}<input name="city" autoComplete="address-level2" minLength={2} maxLength={80} required /></label>
      <label>{t("PIN code")}<input name="postal_code" autoComplete="postal-code" inputMode="numeric" pattern="[1-9][0-9]{5}" title="Six-digit Indian PIN code" required /></label>
    </div>
    <p className="demo-note">{t("Demo checkout. No payment is collected and no shipment is created.")}</p>
    <div className="bag-total"><span>{cart.count} {t(cart.count === 1 ? 'item' : 'items')}</span><strong>{money(cart.total)}</strong></div>
    <button className="button solid wide" disabled={busy}>{t(busy ? 'Placing order…' : 'Place demo order')} <ArrowRight size={18} /></button>
  </form>
}

function StylePicks({ community, categories, onOpen, catalogRevision }: {
  community: Community; categories: string[]; onOpen: (product: Product) => void; catalogRevision: number
}) {
  const t = useText()
  const [items, setItems] = useState<Recommendation[] | null>(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [submitted, setSubmitted] = useState<URLSearchParams | null>(null)

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const data = new FormData(event.currentTarget)
    const query = new URLSearchParams()
    for (const name of ['category', 'style', 'min_price', 'max_price']) query.set(name, String(data.get(name) ?? ''))
    query.set('shoppable', String(data.has('shoppable')))
    setSubmitted(query)
  }

  useEffect(() => {
    if (community === 'All' && !submitted) return
    const query = new URLSearchParams(submitted ?? { shoppable: 'false', max_price: '3500' })
    query.set('community', community)
    const controller = new AbortController()
    setBusy(true)
    setError('')
    request<{ recommendations: Recommendation[] }>(`/recommendations?${query}`, { signal: controller.signal })
      .then(response => setItems(response.recommendations))
      .catch(failure => { if (!controller.signal.aborted) setError(message(failure)) })
      .finally(() => { if (!controller.signal.aborted) setBusy(false) })
    return () => controller.abort()
  }, [community, submitted, catalogRevision])

  return <section className="page-section picks-section" id="style-picks">
    <div className="section-head"><div><p className="kicker"><Sparkles size={15} /> {t("Personalized shopping")}</p><h2>{t("Style picks")}</h2></div><p>{community === 'All' ? t('Find pieces that fit your style and budget.') : `${t(community)} · ${t('Style picks')}`}</p></div>
    <form className="recommendation-form" onSubmit={submit}>
      <div className="recommendation-inputs">
        <label>{t("Garment type")}<select name="category" defaultValue="all">
          <option value="all">{t("Any type")}</option>
          {categories.map(category => <option key={category} value={category}>{t(categoryNames[category] ?? label(category))}</option>)}
        </select></label>
        <label>{t("Style keywords")}<input name="style" placeholder={t("Cotton, festive, navy")} maxLength={100} /></label>
        <label>{t("Minimum (₹)")}<input name="min_price" type="number" defaultValue="0" min="0" max="20000" required /></label>
        <label>{t("Maximum (₹)")}<input name="max_price" type="number" defaultValue="3500" min="1" max="20000" required /></label>
      </div>
      <div className="recommendation-actions"><label className="checkbox"><input type="checkbox" name="shoppable" defaultChecked={community === 'All'} /> {t("In stock only")}</label>
        <button className="button solid" disabled={busy}>{t(busy ? 'Finding picks…' : 'Get recommendations')} <ArrowRight size={17} /></button></div>
    </form>
    {error && <p className="error" role="alert">{error}</p>}
    {items?.length === 0 && <p className="empty-inline" role="status">{t("No pieces match those filters. Try a higher budget or browse the full catalog.")}</p>}
    {items && items.length > 0 && <div className="product-grid recommendation-results" aria-label="Recommended pieces">
      {items.map(item => <ProductCard key={item.product.id} product={item.product} reasons={item.reasons} onOpen={onOpen} community={community} />)}
    </div>}
  </section>
}

function Storefront({ language, changeLanguage }: { language: Language; changeLanguage: (language: Language) => void }) {
  const t = useText()
  const [account, setAccount] = useState<Account | null>(null)
  const [festivals, setFestivals] = useState<Festival[]>([])
  const [products, setProducts] = useState<Product[]>([])
  const [community, setCommunity] = useState<Community>(readCommunity)
  const [catalogCategories, setCatalogCategories] = useState<string[]>([])
  const [studioProducts, setStudioProducts] = useState<Product[]>([])
  const [filter, setFilter] = useState('all')
  const [query, setQuery] = useState('')
  const [searchInput, setSearchInput] = useState('')
  const [sort, setSort] = useState('featured')
  const [available, setAvailable] = useState(() => readCommunity() === 'All')
  const [tryOnOnly, setTryOnOnly] = useState(false)
  const [loading, setLoading] = useState(true)
  const [catalogRevision, setCatalogRevision] = useState(0)
  const [catalogError, setCatalogError] = useState('')
  const [cart, setCart] = useState(emptyCart)
  const [cartReady, setCartReady] = useState(false)
  const [cartError, setCartError] = useState('')
  const [busy, setBusy] = useState(false)
  const [panel, setPanel] = useState<Panel | null>(null)
  const [product, setProduct] = useState<Product | null>(null)
  const [size, setSize] = useState('')
  const [receipt, setReceipt] = useState<Receipt | null>(null)
  const checkoutId = useRef('')

  useEffect(() => {
    const controller = new AbortController()
    request<Cart>('/cart', { signal: controller.signal }).then(value => {
      setCart(value)
      setCartReady(true)
    }).catch(error => { if (!controller.signal.aborted) setCartError(message(error)) })
    request<{ account: Account | null }>('/account', { signal: controller.signal })
      .then(result => {
        if (result.account) {
          setAccount(result.account)
          chooseCommunity(result.account.community)
          changeLanguage(result.account.language)
        }
      })
      .catch(() => {})
    return () => controller.abort()
  }, [])

  useEffect(() => {
    const controller = new AbortController()
    request<{ products: Product[] }>('/products?available=false&community=All&try_on=true', { signal: controller.signal })
      .then(result => setStudioProducts(result.products))
      .catch(() => {})
    return () => controller.abort()
  }, [catalogRevision])

  useEffect(() => {
    const controller = new AbortController()
    setFestivals([])
    request<{ festivals: Festival[] }>(`/festivals?community=${encodeURIComponent(community)}`, { signal: controller.signal })
      .then(result => setFestivals(result.festivals))
      .catch(() => {})
    return () => controller.abort()
  }, [community])

  useEffect(() => {
    const controller = new AbortController()
    const params = new URLSearchParams({ q: query, category: filter, community, available: String(available), try_on: String(tryOnOnly), sort })
    request<{ products: Product[]; categories: string[] }>(`/products?${params}`, { signal: controller.signal }).then(result => {
      setProducts(result.products)
      setCatalogCategories(result.categories)
      setCatalogError('')
    }).catch(error => { if (!controller.signal.aborted) setCatalogError(message(error)) })
      .finally(() => { if (!controller.signal.aborted) setLoading(false) })
    return () => controller.abort()
  }, [filter, query, community, available, tryOnOnly, sort, catalogRevision])

  function chooseCommunity(next: Community) {
    if (next === community) return
    sessionStorage.setItem('virtualwear-community', next)
    setCommunity(next)
    setAvailable(next === 'All' && !tryOnOnly)
    setFilter('all')
    setQuery('')
    setSearchInput('')
    setLoading(true)
  }

  async function accountChanged(next: Account | null) {
    setAccount(next)
    chooseCommunity(next?.community ?? 'All')
    if (next) changeLanguage(next.language)
    checkoutId.current = ''
    setCartReady(false)
    setCart(emptyCart)
    try {
      setCart(await request<Cart>('/cart'))
      setCartReady(true)
      setCartError('')
    } catch (failure) {
      setCartError(message(failure))
    }
  }

  async function selectLanguage(next: Language) {
    changeLanguage(next)
    if (!account) return
    try {
      const result = await request<{ account: Account }>('/account', json('PATCH', {
        community: account.community, language: next,
      }))
      setAccount(result.account)
    } catch {
      changeLanguage(account.language)
    }
  }

  function openProduct(item: Product, initialSize = '') {
    setProduct(item)
    setSize(initialSize || (item.variants.length === 1 ? item.variants[0].size : ''))
    setCartError('')
    setPanel('product')
  }

  function openStudio(item?: Product) {
    const selected = item ?? studioProducts[0]
    if (!selected) return
    setProduct(selected)
    setPanel('fitting')
  }

  async function changeCart(id: string, cartSize: string, quantity: number, mode: 'add' | 'set') {
    setBusy(true)
    setCartError('')
    try {
      const updated = await request<Cart>('/cart/items', json('PUT', { product_id: id, size: cartSize, quantity, mode }))
      setCart(updated)
      setCartReady(true)
      checkoutId.current = ''
      if (mode === 'add') setPanel('bag')
    } catch (failure) {
      setCartError(message(failure))
    } finally {
      setBusy(false)
    }
  }

  async function placeOrder(values: FormData) {
    if (!checkoutId.current) checkoutId.current = crypto.randomUUID()
    setBusy(true)
    setCartError('')
    try {
      const completed = await request<Receipt>('/checkout', json('POST', {
        ...Object.fromEntries(values.entries()), request_id: checkoutId.current,
      }))
      setReceipt(completed)
      setCart(emptyCart)
      setCatalogRevision(revision => revision + 1)
      checkoutId.current = ''
      setPanel('receipt')
    } catch (failure) {
      setCartError(message(failure))
    } finally {
      setBusy(false)
    }
  }

  function openBag() {
    setPanel('bag')
    if (cartReady) return
    request<Cart>('/cart').then(result => { setCart(result); setCartReady(true); setCartError('') })
      .catch(failure => setCartError(message(failure)))
  }

  function browse() {
    setPanel(null)
    document.getElementById('shop')?.scrollIntoView({ block: 'start' })
  }

  return <>
    <a className="skip-link" href="#shop">{t("Skip to collection")}</a>
    <header className="site-header">
      <div className="site-frame header-inner">
        <a href="#" className="brand"><span className="brand-mark">V</span>VirtualWear</a>
        <nav aria-label="Store navigation"><a href="#communities">{t("Communities")}</a><a href="#shop">{t("Collection")}</a><a href="#style-picks">{t("Style picks")}</a>
          <button onClick={() => openStudio()} disabled={!studioProducts.length}>{t("Fitting room")}</button></nav>
        <div className="header-actions">
          <select aria-label={t('Language')} value={language} onChange={event => void selectLanguage(event.target.value as Language)}>
            <option value="en">English</option><option value="hi">हिन्दी</option>
          </select>
          <button className="bag-trigger" onClick={() => setPanel('account')} aria-label={t('Account')}><UserRound size={20} /><span>{t(account ? 'Account' : 'Sign in')}</span></button>
          <button className="bag-trigger" onClick={openBag} aria-label={`${t('Shopping bag')}, ${cart.count} ${t('items')}`}><ShoppingBag size={20} strokeWidth={1.65} /><span>{cart.count}</span></button>
        </div>
      </div>
    </header>

    <main id="top" className="site-frame">
      <section className="hero" aria-labelledby="hero-title">
        <div className="hero-copy">
          <p className="kicker"><span /> {t("The VirtualWear collection")}</p>
          <h1 id="hero-title">{t("Find your fit.")}<br /><em>{t("Wear it well.")}</em></h1>
          <p className="hero-description">{t("Explore everyday favorites and festival collections for your community. Try on selected garments before you buy.")}</p>
          <div className="hero-actions">
            <a className="button solid" href="#shop">{t('Explore the collection')} <ArrowDown size={16} /></a>
            <button className="button text" onClick={() => openStudio()} disabled={!studioProducts.length}>{t('Open fitting room')} <ArrowUpRight size={17} /></button>
          </div>
        </div>
        <div className="hero-media"><img src={assetUrl('/garments/kurta.jpg')} alt="Model wearing the black kurta" fetchPriority="high" />
          <span className="hero-photo-label">Black Kurta <span>·</span> {t("Available for try-on")}</span>
        </div>
      </section>

      <section className="community-bar" id="communities" aria-labelledby="community-title">
        <h2 id="community-title">{t("Shop by community")}</h2>
        <div className="filter-pills" aria-label="Community preference">
          {communities.map(choice => <button key={choice} aria-pressed={community === choice} onClick={() => chooseCommunity(choice)}>
            {t(choice === 'All' ? 'Explore all' : choice)}
          </button>)}
        </div>
        <FestivalLinks festivals={community === 'All' ? festivals.slice(0, 3) : festivals} language={language} onSelect={tag => {
          setAvailable(false)
          setFilter('all')
          setSearchInput(tag)
          setQuery(tag)
        }} />
      </section>

      <section className="page-section" id="shop" aria-labelledby="collection-title">
        <div className="section-head"><div><p className="kicker">{t("Shop the collection")}</p><h2 id="collection-title">{community === 'All' ? t('The collection') : language === 'hi' ? `${t(community)} संग्रह` : `The ${community} collection`}</h2></div>
          <p>{t("Browse the collection and try on pieces marked for the fitting room.")}</p>
        </div>
        <div className="shop-controls">
          <div className="filter-pills" aria-label="Filter by garment type">
            {['all', ...catalogCategories].map(id => <button key={id} aria-pressed={filter === id} onClick={() => {
              if (filter === id) return
              setLoading(true)
              setFilter(id)
            }}>{t(categoryNames[id] ?? label(id))}</button>)}
          </div>
          <div className="catalog-tools">
            <form className="search" onSubmit={event => { event.preventDefault(); setQuery(searchInput.trim()) }}>
              <input value={searchInput} onChange={event => setSearchInput(event.target.value)} placeholder={t("Search catalog")} aria-label={t("Search catalog")} maxLength={100} />
              <button aria-label={t("Search")}><Search size={18} /></button>
            </form>
            <select aria-label={t("Sort collection")} value={sort} onChange={event => setSort(event.target.value)}>
              <option value="featured">{t("Featured")}</option><option value="price_asc">{t("Price: low to high")}</option><option value="price_desc">{t("Price: high to low")}</option><option value="rating">{t("Top rated")}</option>
            </select>
          </div>
        </div>
        <label className="checkbox catalog-toggle"><input type="checkbox" checked={available} onChange={event => {
          const onlyAvailable = event.target.checked
          setAvailable(onlyAvailable)
          if (onlyAvailable) setFilter('all')
        }} /> {t("In stock only")}</label>
        <label className="checkbox catalog-toggle try-on-toggle"><input type="checkbox" checked={tryOnOnly} onChange={event => {
          const onlyTryOn = event.target.checked
          setTryOnOnly(onlyTryOn)
          if (onlyTryOn) {
            setAvailable(false)
            setFilter('all')
          }
        }} /> {t("Try-on available")}</label>
        {catalogError && <p className="error" role="alert">{catalogError}</p>}
        {loading && !products.length && <p role="status" className="empty-inline">{t("Loading the collection…")}</p>}
        {!loading && !catalogError && products.length === 0 && <p className="empty-inline" role="status">{t("No pieces match. Clear the search or change the filters.")}</p>}
        <div className="product-grid" aria-busy={loading}>
          {products.map(item => <ProductCard key={item.id} product={item} onOpen={openProduct} community={community} />)}
        </div>
      </section>

      <section className="studio-banner" aria-labelledby="studio-title">
        <div className="studio-banner-icon"><Camera size={28} strokeWidth={1.3} /></div>
        <div><h2 id="studio-title">{t("Try it on at home")}</h2><p>{t("Upload a photo for a preview, or enter your measurements for a size suggestion.")}</p></div>
        <button className="button outline" onClick={() => openStudio()} disabled={!studioProducts.length}>{t('Enter fitting room')} <ChevronRight size={18} /></button>
      </section>

      <StylePicks key={community} community={community} categories={catalogCategories} onOpen={openProduct} catalogRevision={catalogRevision} />
      <footer className="site-footer"><a className="brand" href="#"><span className="brand-mark">V</span>VirtualWear</a><p>{t("Demo storefront · Prices in INR")}</p><a href="#shop">{t('Back to collection')} <ArrowUpRight size={15} /></a></footer>
    </main>

    {panel === 'product' && product && <Dialog key="product" title={t("Garment details")} close={() => !busy && setPanel(null)}>
      <ProductDetails key={product.id} product={product} initialSize={size} busy={busy} error={cartError} community={community}
        onTry={() => openStudio(product)} onAdd={chosen => changeCart(product.id, chosen, 1, 'add')} />
    </Dialog>}
    {panel === 'fitting' && product && <Dialog key="fitting" title={t("Virtual fitting room")} close={() => setPanel(null)}>
      <FittingRoom initialProduct={product} products={studioProducts.length ? studioProducts : [product]} onShop={openProduct} />
    </Dialog>}
    {panel === 'bag' && <Dialog key="bag" title={`${t('Your bag')} (${cart.count})`} close={() => !busy && setPanel(null)} className="bag-dialog">
      {cartError && <p className="error" role="alert">{cartError}</p>}
      <Bag cart={cart} busy={busy} onQuantity={(id, itemSize, qty) => changeCart(id, itemSize, qty, 'set')}
        onCheckout={() => { setCartError(''); setPanel('checkout') }} onShop={browse} />
    </Dialog>}
    {panel === 'checkout' && <Dialog key="checkout" title={t("Checkout")} close={() => !busy && setPanel(null)} className="narrow-dialog">
      {cartError && <p className="error" role="alert">{cartError}</p>}
      <Checkout cart={cart} busy={busy} onSubmit={placeOrder} onBack={openBag} />
    </Dialog>}
    {panel === 'receipt' && receipt && <Dialog key="receipt" title={t("Order confirmed")} close={() => setPanel(null)} className="narrow-dialog">
      <div className="empty-state receipt"><Check size={33} /><h3>{receipt.id}</h3>
        <p>{receipt.count} {t(receipt.count === 1 ? 'item' : 'items')} · {money(receipt.total)}</p>
        <p>{t("Your demo order is recorded. No payment was collected.")}</p>
        <button className="button solid" onClick={browse}>{t('Continue shopping')} <ArrowRight size={17} /></button>
      </div>
    </Dialog>}
    {panel === 'account' && <Dialog key="account" title={t('Account')} close={() => setPanel(null)} className="narrow-dialog">
      <AccountPanel account={account} community={community} language={language} onChange={accountChanged} onReview={() => setPanel('reviewer')} />
    </Dialog>}
    {panel === 'reviewer' && <Dialog key="reviewer" title={t('Seller verification')} close={() => setPanel(null)} className="narrow-dialog">
      <ReviewerPanel onReview={() => setCatalogRevision(revision => revision + 1)} />
    </Dialog>}
  </>
}

function App() {
  const [language, setLanguage] = useState<Language>(() => localStorage.getItem('virtualwear-language') === 'hi' ? 'hi' : 'en')
  useEffect(() => {
    document.documentElement.lang = language
    localStorage.setItem('virtualwear-language', language)
  }, [language])
  return <LanguageContext.Provider value={language}>
    <Storefront language={language} changeLanguage={setLanguage} />
  </LanguageContext.Provider>
}

createRoot(document.getElementById('root')!).render(<StrictMode><App /></StrictMode>)
