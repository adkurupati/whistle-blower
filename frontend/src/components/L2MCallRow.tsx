import type { components } from '@/api/schema'

export type L2MCall = components['schemas']['CitedCall']

function rulingClass(rating: string | null): string {
  if (rating === 'CC' || rating === 'CNC') {
    return 'bg-green-100 text-green-800 dark:bg-green-900/40 dark:text-green-200'
  }
  if (rating === 'IC' || rating === 'INC') {
    return 'bg-red-100 text-red-800 dark:bg-red-900/40 dark:text-red-200'
  }
  return 'bg-muted text-muted-foreground'
}

/** One reviewed play: used on the game page and under chat answers. */
export function L2MCallRow({ call }: { call: L2MCall }) {
  const people = [call.committing, call.disadvantaged].filter(Boolean).join(' / ')
  return (
    <div className="text-sm">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
        <span className="tabular-nums text-muted-foreground">
          {call.period} {call.clock}
        </span>
        <span className="font-medium">{call.call_type}</span>
        <span
          className={`rounded-full px-2 py-0.5 text-xs font-medium ${rulingClass(call.call_rating)}`}
        >
          {call.ruling}
        </span>
      </div>
      {people && <p className="mt-1">{people}</p>}
      {call.comment && <p className="mt-1 text-muted-foreground">{call.comment}</p>}
    </div>
  )
}
