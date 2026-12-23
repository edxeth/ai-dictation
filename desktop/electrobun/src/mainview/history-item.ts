export type TranscriptPayload = {
  schema_version: number;
  transcript: string;
  normalized_transcript?: string;
  device?: string;
  metadata?: Record<string, unknown>;
};

export type TranscriptHistoryItem = {
  id: string;
  completed_at: number;
  payload: TranscriptPayload;
};

export function formatTimestamp(timestamp: number | null): string {
  if (!timestamp) return "—";
  return new Date(timestamp * 1000).toLocaleTimeString([], {
    hour: "numeric",
    minute: "2-digit",
    second: "2-digit",
  });
}

export function escapeHtml(value: string): string {
  return value
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

export function renderHistoryActionIcon(copied: boolean): string {
  if (copied) {
    return `
      <svg viewBox="0 0 20 20" aria-hidden="true" focusable="false">
        <path d="M16.4 5.4a1 1 0 0 1 0 1.4l-7 7a1 1 0 0 1-1.4 0L4.6 10.4A1 1 0 1 1 6 9l2.7 2.7 6.3-6.3a1 1 0 0 1 1.4 0Z" fill="currentColor"></path>
      </svg>
    `;
  }

  return `
    <svg viewBox="0 0 20 20" aria-hidden="true" focusable="false">
      <path d="M7 3.5A2.5 2.5 0 0 1 9.5 1h5A2.5 2.5 0 0 1 17 3.5v7A2.5 2.5 0 0 1 14.5 13h-5A2.5 2.5 0 0 1 7 10.5v-7Zm2.5-.5a.5.5 0 0 0-.5.5v7a.5.5 0 0 0 .5.5h5a.5.5 0 0 0 .5-.5v-7a.5.5 0 0 0-.5-.5h-5Z" fill="currentColor"></path>
      <path d="M3 6.5A2.5 2.5 0 0 1 5.5 4H6v2H5.5a.5.5 0 0 0-.5.5v8a.5.5 0 0 0 .5.5h6a.5.5 0 0 0 .5-.5V14h2v.5A2.5 2.5 0 0 1 11.5 17h-6A2.5 2.5 0 0 1 3 14.5v-8Z" fill="currentColor"></path>
    </svg>
  `;
}

export function renderHistoryItem(item: TranscriptHistoryItem, isCopied: boolean): string {
  const payload = item.payload;
  const cancelled = Boolean(payload.metadata?.cancelled_before_recording);
  const transcript = payload.transcript?.trim() || "";
  const body =
    transcript ||
    (cancelled ? "Cancelled before recording started." : "No transcript text was returned.");
  const device = payload.device ? ` · ${escapeHtml(String(payload.device))}` : "";
  // The bridge knows that text or audio of this dictation may be missing, and
  // its warning says where the recording is.
  const warning = payload.metadata?.warning;
  const flag = payload.metadata?.truncated ? "Cut off, end may be missing" : warning;
  const cutOff = flag
    ? `<div class="history-flag" title="${escapeHtml(String(warning ?? "The text was cut off, so the end may be missing."))}">${escapeHtml(String(flag))}</div>`
    : "";
  const copyAction = transcript
    ? `<button class="history-copy secondary ${isCopied ? "is-copied" : ""}" data-id="${escapeHtml(item.id)}" data-copy="${encodeURIComponent(transcript)}" aria-label="${isCopied ? "Copied" : "Copy transcript"}" title="${isCopied ? "Copied" : "Copy transcript"}">${renderHistoryActionIcon(isCopied)}</button>`
    : "";
  return `
    <article class="history-item ${cancelled ? "cancelled" : ""}${cutOff ? " cut-off" : ""}">
      <div class="history-header">
        <div class="history-time">${escapeHtml(formatTimestamp(item.completed_at))}${device}</div>
        <div class="history-actions">${copyAction}</div>
      </div>
      ${cutOff}
      <div class="history-body ${transcript ? "" : "muted"}">${escapeHtml(body)}</div>
    </article>
  `;
}
