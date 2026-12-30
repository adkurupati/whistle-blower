import { useQuery } from '@tanstack/react-query'
import { useEffect } from 'react'
import { useLocation } from 'react-router-dom'

import { apiGet } from '@/api/client'
import type { components } from '@/api/schema'
import { L2MCallRow } from '@/components/L2MCallRow'
import { cn } from '@/lib/utils'

type L2MReportOut = components['schemas']['L2MReportOut']

/** A game's Last Two Minute report. RefereeAI citations link to rows here
 * as #call-<id>. */
export function L2MReport({ gameId }: { gameId: string }) {
  const { hash, key } = useLocation()
  const { data, isLoading, isError } = useQuery({
    queryKey: ['l2m', gameId],
    queryFn: () => apiGet<L2MReportOut>(`/games/${gameId}/l2m`),
  })

  // The browser's own jump-to-hash runs before the rows exist, so do it once
  // they do. `key` changes on every navigation, so re-clicking the same
  // citation scrolls again.
  useEffect(() => {
    if (!data || !hash.startsWith('#call-')) return
    document.getElementById(hash.slice(1))?.scrollIntoView({ block: 'center' })
  }, [data, hash, key])

  return (
    <section className="mt-10">
      <h2 className="text-xl font-semibold tracking-tight mb-3">
        Last Two Minute report
      </h2>
      {isLoading && <p className="text-muted-foreground">Loading report…</p>}
      {isError && (
        <p className="text-sm text-destructive">Couldn't load the L2M report.</p>
      )}
      {data && data.status !== 'report' && (
        <p className="text-sm text-muted-foreground">
          {data.status === 'no_report'
            ? 'The NBA had no L2M report for this game when we last checked. Only games that are close in the last two minutes get one.'
            : "We don't have an L2M report on file for this game."}
        </p>
      )}
      {data?.status === 'report' && (
        <ul className="divide-y rounded-md border">
          {data.calls.map((call) => (
            <li
              key={call.l2m_call_id}
              id={`call-${call.l2m_call_id}`}
              className={cn(
                'p-4',
                hash === `#call-${call.l2m_call_id}` && 'bg-muted ring-2 ring-inset ring-ring',
              )}
            >
              <L2MCallRow call={call} />
            </li>
          ))}
        </ul>
      )}
    </section>
  )
}
