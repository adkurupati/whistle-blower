import { useMutation } from '@tanstack/react-query'
import { MessageCircle, Send, X } from 'lucide-react'
import { useEffect, useRef, useState, type FormEvent } from 'react'
import { Link } from 'react-router-dom'

import { apiPost } from '@/api/client'
import type { components } from '@/api/schema'
import { L2MCallRow, type L2MCall } from '@/components/L2MCallRow'
import { Button } from '@/components/ui/button'

type ChatIn = components['schemas']['ChatIn']
type ChatOut = components['schemas']['ChatOut']
type ClarifyOption = components['schemas']['ClarifyOption']

type Entry =
  | { id: number; from: 'user'; text: string }
  | { id: number; from: 'bot'; answer: ChatOut }

const EXAMPLE = 'Did Tatum travel at the end of OT vs the Raptors on Nov 16, 2024?'
const TIMEZONE = Intl.DateTimeFormat().resolvedOptions().timeZone

/** RefereeAI. Mounted in AppLayout so the conversation survives navigation
 * to a cited play; it's gone on reload. */
export function ChatPanel() {
  const [open, setOpen] = useState(false)
  const [draft, setDraft] = useState('')
  const [entries, setEntries] = useState<Entry[]>([])
  const nextId = useRef(0)
  const endRef = useRef<HTMLDivElement>(null)
  const inputRef = useRef<HTMLInputElement>(null)
  const openerRef = useRef<HTMLButtonElement>(null)

  const last = entries.findLast((e) => e.from === 'bot')

  const ask = useMutation({
    mutationFn: (body: ChatIn) => apiPost<ChatOut>('/chat', body),
    onSuccess: (answer) =>
      setEntries((es) => [...es, { id: nextId.current++, from: 'bot', answer }]),
  })

  useEffect(() => {
    if (open) inputRef.current?.focus()
  }, [open])

  useEffect(() => {
    if (open) endRef.current?.scrollIntoView({ block: 'end' })
  }, [open, entries, ask.isPending, ask.isError])

  function send(message: string, choice?: ClarifyOption['choice']) {
    if (ask.isPending) return
    setEntries((es) => [...es, { id: nextId.current++, from: 'user', text: message }])
    ask.mutate({
      message,
      choice,
      state: last?.answer.state,
      timezone: TIMEZONE,
    })
  }

  function onSubmit(e: FormEvent) {
    e.preventDefault()
    const message = draft.trim()
    if (!message || ask.isPending) return
    setDraft('')
    send(message)
  }

  function close() {
    setOpen(false)
    openerRef.current?.focus()
  }

  function startOver() {
    ask.reset()
    setEntries([])
    inputRef.current?.focus()
  }

  return (
    <>
      <Button
        ref={openerRef}
        size="lg"
        className="fixed right-4 bottom-4 z-40 shadow-lg"
        aria-expanded={open}
        onClick={() => setOpen(true)}
      >
        <MessageCircle /> Ask RefereeAI
      </Button>

      {open && (
        <div
          role="dialog"
          aria-label="RefereeAI chat"
          onKeyDown={(e) => e.key === 'Escape' && close()}
          className="fixed inset-0 z-50 flex flex-col border bg-background shadow-xl sm:inset-auto sm:right-4 sm:bottom-4 sm:h-[36rem] sm:max-h-[calc(100dvh-2rem)] sm:w-[26rem] sm:rounded-lg"
        >
          <div className="flex items-center gap-2 border-b px-4 py-3">
            <h2 className="font-semibold tracking-tight">RefereeAI</h2>
            <div className="ml-auto flex items-center gap-1">
              {entries.length > 0 && (
                <Button variant="ghost" size="sm" onClick={startOver} disabled={ask.isPending}>
                  Start over
                </Button>
              )}
              <Button variant="ghost" size="icon" aria-label="Close chat" onClick={close}>
                <X />
              </Button>
            </div>
          </div>

          <div className="flex-1 space-y-4 overflow-y-auto p-4" aria-live="polite">
            {entries.length === 0 && (
              <div className="text-sm text-muted-foreground">
                <p>
                  Ask about a play in the last two minutes of a close game. Answers come
                  only from the NBA's Last Two Minute reports.
                </p>
                <button
                  type="button"
                  onClick={() => send(EXAMPLE)}
                  className="mt-3 rounded-md border px-3 py-2 text-left text-foreground hover:bg-muted"
                >
                  {EXAMPLE}
                </button>
              </div>
            )}

            {entries.map((entry) =>
              entry.from === 'user' ? (
                <p
                  key={entry.id}
                  className="ml-auto w-fit max-w-[85%] rounded-lg bg-primary px-3 py-2 text-sm break-words text-primary-foreground"
                >
                  {entry.text}
                </p>
              ) : (
                <BotAnswer
                  key={entry.id}
                  answer={entry.answer}
                  // Old questions stay visible but can't be answered twice.
                  active={entry === last && !ask.isPending}
                  onPick={(o) => send(o.label, o.choice)}
                  onFollowLink={() => {
                    // On a phone the panel covers the page being opened.
                    if (window.matchMedia('(max-width: 639px)').matches) setOpen(false)
                  }}
                />
              ),
            )}

            {ask.isPending && (
              <p className="text-sm text-muted-foreground">Checking the reports…</p>
            )}
            {ask.isError && (
              <div className="rounded-md border border-destructive/50 bg-destructive/5 p-3 text-sm">
                <p>{ask.error instanceof Error ? ask.error.message : 'Something went wrong.'}</p>
                <Button
                  variant="outline"
                  size="sm"
                  className="mt-2"
                  onClick={() => ask.variables && ask.mutate(ask.variables)}
                >
                  Try again
                </Button>
              </div>
            )}
            <div ref={endRef} />
          </div>

          <form onSubmit={onSubmit} className="border-t p-3">
            <div className="flex gap-2">
              <input
                ref={inputRef}
                value={draft}
                onChange={(e) => setDraft(e.target.value)}
                maxLength={500}
                aria-label="Your question"
                placeholder="Player, call, time left, game"
                className="h-9 min-w-0 flex-1 rounded-lg border bg-background px-3 text-base outline-none focus-visible:border-ring focus-visible:ring-3 focus-visible:ring-ring/50 sm:text-sm"
              />
              <Button
                type="submit"
                size="icon-lg"
                aria-label="Send"
                disabled={!draft.trim() || ask.isPending}
              >
                <Send />
              </Button>
            </div>
            <p className="mt-2 text-xs text-muted-foreground">
              Messages may be sent to a third-party AI service. Don't include personal
              information.
            </p>
          </form>
        </div>
      )}
    </>
  )
}

function BotAnswer({
  answer,
  active,
  onPick,
  onFollowLink,
}: {
  answer: ChatOut
  active: boolean
  onPick: (option: ClarifyOption) => void
  onFollowLink: () => void
}) {
  const { citations = [], related = [], options = [] } = answer
  return (
    <div className="max-w-[95%] space-y-2 text-sm">
      <p className="break-words">{answer.text}</p>
      {options.length > 0 && (
        <div className="flex flex-wrap gap-2">
          {options.map((o) => (
            <Button
              key={o.label}
              variant="outline"
              size="sm"
              className="h-auto min-h-7 py-1 text-left whitespace-normal"
              disabled={!active}
              onClick={() => onPick(o)}
            >
              {o.label}
            </Button>
          ))}
        </div>
      )}
      <Sources
        title={`${citations.length} cited L2M ${citations.length === 1 ? 'entry' : 'entries'}`}
        calls={citations}
        onFollowLink={onFollowLink}
      />
      <Sources
        title="Possibly related plays from this game"
        calls={related}
        onFollowLink={onFollowLink}
      />
    </div>
  )
}

function Sources({
  title,
  calls,
  onFollowLink,
}: {
  title: string
  calls: L2MCall[]
  onFollowLink: () => void
}) {
  if (calls.length === 0) return null
  return (
    <details className="rounded-md border">
      <summary className="cursor-pointer px-3 py-2 font-medium">{title}</summary>
      <ul className="divide-y border-t">
        {calls.map((call) => (
          <li key={call.l2m_call_id} className="p-3">
            <L2MCallRow call={call} />
            <p className="mt-2 text-xs text-muted-foreground">
              {call.game_label}, {call.game_date} · entry {call.l2m_call_id} ·{' '}
              <Link
                to={call.link}
                onClick={onFollowLink}
                className="text-foreground underline underline-offset-2"
              >
                View in game
              </Link>
            </p>
          </li>
        ))}
      </ul>
    </details>
  )
}
