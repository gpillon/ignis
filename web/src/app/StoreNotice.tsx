import { dismissStoreNotice, useStoreNotice } from "../store/index.ts";

/**
 * Said once, when the browser refused the Playground's store (GitHub #791):
 * nothing failed, but nothing is kept once the page reloads.
 */
export function StoreNotice() {
  const { shown } = useStoreNotice();
  if (!shown) return null;
  return (
    <div role="status" className="flex shrink-0 items-start justify-between gap-4 border-b border-line border-l-2 border-l-ember bg-surface py-2 pl-4 pr-2">
      <div>
        <h2 className="font-display text-[14px] font-semibold text-ink">Nothing is kept after a reload</h2>
        <p className="mt-1 text-[13px] leading-snug text-ash">
          This browser does not let the Playground keep data for this page (site data may be blocked for it). Your sessions, files and
          pictures work until the page closes or reloads, then they are gone.
        </p>
      </div>
      <button type="button" onClick={dismissStoreNotice} className="shrink-0 px-2 py-1 font-display text-[12px] text-ash hover:text-ink">
        Dismiss
      </button>
    </div>
  );
}
