import { Camera, ImageUp, Ruler, ScanLine, X } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import type { FormEvent } from 'react'
import { json, message, request } from './api'
import type { FitPreference, FitResult, Preview, Product } from './api'

import { useText } from './language'

const garmentGroups = {
  abaya: 'Abayas',
  dress: 'Dresses',
  kurta: 'Kurtas',
  top: 'Tops',
}

export function SizeChart({ product }: { product: Product }) {
  const t = useText()
  return (
    <details className="size-chart">
      <summary>{t("View sample size chart")}</summary>
      <table>
        <thead><tr><th>{t("Size")}</th><th>{t("Shoulder up to")}</th><th>{t("Hip up to")}</th></tr></thead>
        <tbody>{product.variants.map(variant => (
          <tr key={variant.size}><th scope="row">{variant.size}</th><td>{variant.shoulder_max} cm</td><td>{variant.hip_max} cm</td></tr>
        ))}</tbody>
      </table>
      <small>{t("Illustrative body widths in centimeters.")}</small>
    </details>
  )
}

function FitCard({ result, onChoose }: { result: FitResult; onChoose?: (size: string) => void }) {
  const t = useText()
  const size = result.size
  return (
    <div className="fit-card" role="status">
      <Ruler size={21} aria-hidden="true" />
      <div>
        <strong>{size ? `${t('Suggested size')} ${size}` : t('Outside the sample size chart')}</strong>
        <p>{t("Shoulder")} {result.shoulder_cm} cm · Hip {result.hip_cm} cm</p>
      </div>
      {size && onChoose && <button className="button outline small" onClick={() => onChoose(size)}>{t("Shop size")} {size}</button>}
    </div>
  )
}

export function FittingRoom({ products, initialProduct, onShop }: {
  products: Product[]
  initialProduct: Product
  onShop: (product: Product, size: string) => void
}) {
  const t = useText()
  const [product, setProduct] = useState(initialProduct)
  const [mode, setMode] = useState<'photo' | 'manual'>('photo')
  const [file, setFile] = useState<File | null>(null)
  const [fit, setFit] = useState<FitPreference>('regular')
  const [height, setHeight] = useState('165')
  const [preview, setPreview] = useState<Preview | null>(null)
  const [previewView, setPreviewView] = useState<'compare' | 'original'>('compare')
  const [manual, setManual] = useState<FitResult | null>(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const operation = useRef<AbortController | null>(null)
  const picker = useRef<HTMLInputElement>(null)
  useEffect(() => () => operation.current?.abort(), [])

  function chooseFile(next: File | null) {
    setPreview(null)
    setError('')
    setFile(null)
    if (!next) return
    if (!['image/jpeg', 'image/png'].includes(next.type) || next.size > 8 * 1024 * 1024) {
      setError('Choose a JPEG or PNG photo up to 8 MB.')
      return
    }
    setFile(next)
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const values = new FormData(event.currentTarget)
    const controller = new AbortController()
    operation.current = controller
    setBusy(true)
    setError('')
    try {
      if (mode === 'photo' && file) {
        const query = new URLSearchParams({ height_cm: height, fit })
        const result = await request<Preview>(`/products/${product.id}/try-on?${query}`, {
          method: 'POST', headers: { 'Content-Type': file.type }, body: file, signal: controller.signal,
        })
        setPreview(result)
        setPreviewView('compare')
      }
      if (mode === 'manual') {
        const result = await request<FitResult>(`/products/${product.id}/fit`, {
          ...json('POST', { shoulder_cm: Number(values.get('shoulder')), hip_cm: Number(values.get('hip')), fit }),
          signal: controller.signal,
        })
        setManual(result)
      }
    } catch (failure) {
      if (!controller.signal.aborted) setError(message(failure))
    } finally {
      if (!controller.signal.aborted) setBusy(false)
    }
  }

  return (
    <div className="studio-grid">
      <form className="studio-setup" onSubmit={submit}>
        {product.has_size_chart && <div className="mode-switch" aria-label="Fitting method">
          <button type="button" aria-pressed={mode === 'photo'} disabled={busy} onClick={() => { setMode('photo'); setError('') }}><Camera size={17} /> {t("Photo try-on")}</button>
          <button type="button" aria-pressed={mode === 'manual'} disabled={busy} onClick={() => { setMode('manual'); setError('') }}><Ruler size={17} /> {t("Manual sizing")}</button>
        </div>}

        <label>{t("Garment")}
          <select value={product.id} disabled={busy} onChange={event => {
            const next = products.find(item => item.id === event.target.value) ?? initialProduct
            setProduct(next)
            if (!next.has_size_chart) setMode('photo')
            setPreview(null)
            setManual(null)
            setError('')
          }}>
            {Object.entries(garmentGroups).map(([category, title]) => {
              const garments = products.filter(item => item.category === category)
              return garments.length > 0 && <optgroup key={category} label={t(title)}>
                {garments.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
              </optgroup>
            })}
          </select>
        </label>

        {mode === 'photo' ? <>
          <label className="photo-upload">
            <ImageUp size={25} />
            <span>{file?.name ?? t('Choose a full-body photo')}</span>
            <small>{t("JPEG or PNG · 8 MB max")}</small>
            <input ref={picker} disabled={busy} type="file" accept="image/jpeg,image/png,.jpg,.jpeg,.png" onChange={event => chooseFile(event.target.files?.[0] ?? null)} />
          </label>
          {file && <button className="text-action" type="button" disabled={busy} onClick={() => {
            if (picker.current) picker.current.value = ''
            chooseFile(null)
          }}><X size={15} /> {t("Remove photo")}</button>}
          {product.has_size_chart && <label>{t("Height (cm)")}
            <input type="number" value={height} min="120" max="220" required disabled={busy}
              onChange={event => { setHeight(event.target.value); setPreview(null) }} />
          </label>}
        </> : <div className="form-row">
          <label>{t("Shoulder width (cm)")}<input name="shoulder" type="number" min="1" max="100" step=".1" required disabled={busy} onChange={() => setManual(null)} /></label>
          <label>{t("Hip width (cm)")}<input name="hip" type="number" min="1" max="150" step=".1" required disabled={busy} onChange={() => setManual(null)} /></label>
        </div>}

        {product.has_size_chart && <label>{t("Preferred fit")}
          <select value={fit} disabled={busy} onChange={event => {
            setFit(event.target.value as FitPreference)
            setPreview(null)
            setManual(null)
          }}>
            <option value="close">{t("Close")}</option><option value="regular">{t("Regular")}</option><option value="relaxed">{t("Relaxed")}</option>
          </select>
        </label>}
        {error && <p className="error" role="alert">{error}</p>}
        <button className="button solid" disabled={busy || (mode === 'photo' && !file)}>
          {t(busy ? 'Working…' : mode === 'photo' ? 'Generate preview' : 'Find my size')}
        </button>
        {product.has_size_chart && <SizeChart product={product} />}
      </form>

      <div className="studio-output" aria-busy={busy}>
        {mode === 'photo' && preview ? <>
          {preview.refined_preview && <div className="mode-switch render-switch" aria-label="Preview comparison">
            <button type="button" aria-pressed={previewView === 'compare'} onClick={() => setPreviewView('compare')}>{t("Compare renderers")}</button>
            <button type="button" aria-pressed={previewView === 'original'} onClick={() => setPreviewView('original')}>{t("Show original")}</button>
          </div>}
          {preview.refined_preview && previewView === 'compare' ? <div className="preview-pair">
            <figure><img src={preview.preview} alt={`Current preview of ${product.name}`} /><figcaption>{t("Current preview")}</figcaption></figure>
            <figure><img src={preview.refined_preview} alt={`Fine-tuned preview of ${product.name}`} /><figcaption>{t("Fine-tuned preview · research")}</figcaption></figure>
          </div> : <div className="preview-pair">
            <figure><img src={preview.original} alt="Original uploaded photo" /><figcaption>{t("Original")}</figcaption></figure>
            <figure><img src={preview.preview} alt={`Virtual try-on of ${product.name}`} /><figcaption>{t("Virtual try-on")}</figcaption></figure>
          </div>}
          {preview.fit ? <FitCard result={preview.fit} onChoose={size => onShop(product, size)} /> :
            <p className="muted">{t(product.has_size_chart
              ? "For a photo-based size estimate, keep your head and both feet visible. You can also enter measurements manually."
              : "Size guidance is unavailable for this garment.")}</p>}
        </> : mode === 'manual' && manual ? <FitCard result={manual} onChoose={size => onShop(product, size)} /> :
          <div className="preview-empty">
            <ScanLine size={54} strokeWidth={1} aria-hidden="true" />
            <h3>{t(busy ? 'Finding your fit' : mode === 'photo' ? 'Your preview goes here' : 'Find your best size')}</h3>
            <p>{t(mode === 'photo' ? 'Stand straight with your shoulders, hips, and feet in frame.' : 'Measure straight across your shoulders and hips to compare with the sample chart.')}</p>
          </div>}
        <p className="privacy-note">{t(mode === 'photo' ? 'Your photo is processed in memory. Closing the fitting room clears it from this page.' : 'Fit suggestions use illustrative size charts.')}</p>
      </div>
    </div>
  )
}
