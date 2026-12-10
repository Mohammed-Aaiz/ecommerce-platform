import { useEffect, useState } from 'react'
import type { FormEvent } from 'react'
import { communities, json, message, request, saveAccountToken } from './api'
import type { Account, Community, Language } from './api'
import { useText } from './language'

interface Verification {
  id: number
  community: Community
  seller_name: string
  product_id: string
  evidence: string
  status: 'pending' | 'approved' | 'rejected'
}
type VerificationResponse = { verifications: Verification[] }

function CommunityOptions({ allowAll = true }: { allowAll?: boolean }) {
  const t = useText()
  return <>{communities.filter(choice => allowAll || choice !== 'All').map(choice =>
    <option key={choice} value={choice}>{t(choice === 'All' ? 'Explore all' : choice)}</option>
  )}</>
}

function Preferences({ community, language }: { community: Community; language: Language }) {
  const t = useText()
  return <div className="form-row">
    <label>{t('Community')}<select name="community" defaultValue={community}><CommunityOptions /></select></label>
    <label>{t('Language')}<select name="language" defaultValue={language}><option value="en">English</option><option value="hi">हिन्दी</option></select></label>
  </div>
}

export function AccountPanel({ account, community, language, onChange, onReview }: {
  account: Account | null; community: Community; language: Language
  onChange: (account: Account | null) => Promise<void>; onReview: () => void
}) {
  const t = useText()
  const [mode, setMode] = useState<'register' | 'login'>('register')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [status, setStatus] = useState('')

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const values = Object.fromEntries(new FormData(event.currentTarget))
    if (values.seller_name === '') delete values.seller_name
    const path = account ? '/account' : '/account/' + mode
    setBusy(true)
    setError('')
    setStatus('')
    try {
      const result = await request<{ account: Account; token?: string }>(path, json(account ? 'PATCH' : 'POST', values))
      if (!account) saveAccountToken(result.token)
      await onChange(result.account)
      setStatus('Preferences saved.')
    } catch (failure) {
      setError(message(failure))
    } finally {
      setBusy(false)
    }
  }

  async function signOut() {
    setBusy(true)
    setError('')
    try {
      await request('/account/logout', { method: 'POST' })
      saveAccountToken()
      await onChange(null)
      setStatus('')
    } catch (failure) {
      setError(message(failure))
    } finally {
      setBusy(false)
    }
  }

  return <div className="account-panel">
    {!account && <div className="mode-switch" aria-label={t('Account action')}>
      <button type="button" aria-pressed={mode === 'register'} disabled={busy} onClick={() => { setMode('register'); setError('') }}>{t('Create account')}</button>
      <button type="button" aria-pressed={mode === 'login'} disabled={busy} onClick={() => { setMode('login'); setError('') }}>{t('Sign in')}</button>
    </div>}
    <form className="checkout-form" key={account?.email ?? mode} onSubmit={submit}>
      {account ? <>
        <p><strong>{account.name}</strong> · {account.email}</p>
        <Preferences community={account.community} language={account.language} />
      </> : <>
        {mode === 'register' && <label>{t('Full name')}<input name="name" autoComplete="name" minLength={2} maxLength={100} required /></label>}
        <label>{t('Email')}<input type="email" name="email" autoComplete="email" maxLength={150} required /></label>
        <label>{t('Password')}<input type="password" name="password" autoComplete={mode === 'login' ? 'current-password' : 'new-password'} minLength={10} maxLength={128} required /></label>
        {mode === 'register' && <>
          <p className="muted">{t('Choose a community to personalize the store, or choose Explore all.')}</p>
          <Preferences community={community} language={language} />
          <label>{t('Shop name (optional for sellers)')}<input name="seller_name" maxLength={100} /></label>
        </>}
      </>}
      <button className="button solid" disabled={busy}>{t(account ? 'Save preferences' : mode === 'login' ? 'Sign in' : 'Create my account')}</button>
    </form>
    {status && <p role="status">{t(status)}</p>}
    {error && <p role="alert" className="error">{error}</p>}
    {account && <button className="text-action" disabled={busy} onClick={signOut}>{t('Sign out')}</button>}
    {account?.seller_name && <SellerPanel />}
    <button className="text-action" disabled={busy} onClick={onReview}>{t('Reviewer access')}</button>
  </div>
}

function SellerPanel() {
  const t = useText()
  const [reviews, setReviews] = useState<Verification[]>([])
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    const controller = new AbortController()
    request<VerificationResponse>('/seller/verifications', { signal: controller.signal })
      .then(result => setReviews(result.verifications))
      .catch(failure => { if (!controller.signal.aborted) setError(message(failure)) })
    return () => controller.abort()
  }, [])

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const form = event.currentTarget
    setBusy(true)
    setError('')
    try {
      const result = await request<VerificationResponse>('/seller/verifications',
        json('POST', Object.fromEntries(new FormData(form))))
      setReviews(result.verifications)
      form.reset()
    } catch (failure) {
      setError(message(failure))
    } finally {
      setBusy(false)
    }
  }

  return <section className="verification-panel">
    <h3>{t('Seller verification')}</h3>
    <p className="muted">{t('Request a review for a catalog product in a specific community. Find the product code in its details.')}</p>
    <form className="checkout-form" onSubmit={submit}>
      <div className="form-row">
        <label>{t('Community')}<select name="community"><CommunityOptions allowAll={false} /></select></label>
        <label>{t('Product code')}<input name="product_id" placeholder="P057" pattern="P[0-9]{3}" required /></label>
      </div>
      <label>{t('Evidence URL')}<input name="evidence" type="url" placeholder="https://" required /></label>
      <button className="button outline" disabled={busy}>{t('Request verification')}</button>
    </form>
    {error && <p className="error" role="alert">{error}</p>}
    <ul className="review-list" aria-live="polite">
      {reviews.map(review => <li key={review.id}>{review.product_id} · {t(review.community)} · <strong>{t(review.status)}</strong></li>)}
    </ul>
  </section>
}

export function ReviewerPanel({ onReview }: { onReview: () => void }) {
  const t = useText()
  const [token, setToken] = useState('')
  const [reviews, setReviews] = useState<Verification[] | null>(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  async function doReview(id?: number, status?: 'approved' | 'rejected') {
    setBusy(true)
    setError('')
    const init = status ? json('PATCH', { status }) : undefined
    const headers = new Headers(init?.headers)
    headers.set('X-Admin-Token', token)
    try {
      const result = await request<VerificationResponse>('/reviewer/verifications' + (id ? '/' + id : ''), { ...init, headers })
      setReviews(result.verifications)
      if (status) onReview()
    } catch (failure) {
      setReviews(null)
      setError(message(failure))
    } finally {
      setBusy(false)
    }
  }

  return <div className="account-panel">
    <form className="checkout-form" onSubmit={event => { event.preventDefault(); void doReview() }}>
      <label>{t('Reviewer token')}<input type="password" value={token} autoComplete="off" onChange={event => { setToken(event.target.value); setReviews(null) }} required /></label>
      <button className="button solid" disabled={busy}>{t('Load requests')}</button>
    </form>
    {error && <p className="error" role="alert">{error}</p>}
    {reviews?.length === 0 && <p role="status">{t('No verification requests yet.')}</p>}
    {reviews && <ul className="review-list">{reviews.map(review => <li key={review.id}>
      <strong>{review.seller_name}</strong> · {review.product_id} · {t(review.community)} · {t(review.status)}
      <p className="evidence-link">{review.evidence}</p>
      {review.status === 'pending' && <div className="detail-actions">
        <button className="button outline small" disabled={busy} onClick={() => void doReview(review.id, 'approved')}>{t('Approve')}</button>
        <button className="button outline small" disabled={busy} onClick={() => void doReview(review.id, 'rejected')}>{t('Reject')}</button>
      </div>}
    </li>)}</ul>}
  </div>
}
