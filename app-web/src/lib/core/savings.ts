import { record, type Client } from "./client";
import type { Model } from "./models";

/** One price tier, per 1M tokens. A null `cachedInput` bills cached tokens at `input`. */
export type Tier = { promptTokensUpTo: number | null; input: number; cachedInput: number | null; output: number };
export type PriceEntry = {
  key: string;
  label: string;
  match: string[];
  provider: string;
  apiModel: string;
  source: string;
  basis: "official" | "nearest";
  note: string;
  tiers: Tier[];
};
export type PriceBook = { checked: string; currency: string; unit: string; models: PriceEntry[] };
/** One request's tokens: `prompt` excludes the cached ones, `completion` includes reasoning. */
export type TokenSplit = { prompt: number; cached: number; completion: number };
export type Totals = TokenSplit & { requests: number; cost: number };
/**
 * `key` is unique per row. `paid` names the cloud provider a request was sent to: money spent, never a saving;
 * `unverified` marks an old reply whose `@` model could be a provider's or a LAN peer's, so it is not counted either.
 */
export type SavingsRow = Totals & { key: string; model: string; entry: PriceEntry | null; paid?: string; unverified?: boolean };

const count = (v: unknown) => (typeof v === "number" && Number.isFinite(v) && v >= 0 ? Math.floor(v) : 0);
const price = (v: unknown) => (typeof v === "number" && Number.isFinite(v) && v >= 0 ? v : null);
const str = (v: unknown) => (typeof v === "string" ? v : "");

/**
 * The server's `/v1/usage/prices`, or null when it is not a version-1 book the server itself would accept: every entry
 * has match strings and tiers, every price is finite and not negative, and tier bounds ascend to an unbounded last tier.
 */
export function parseBook(value: unknown): PriceBook | null {
  const b = record(value);
  if (b.version !== 1 || !Array.isArray(b.models)) return null;
  const models: PriceEntry[] = [];
  for (const raw of b.models) {
    const e = record(raw);
    const rawMatch = Array.isArray(e.match) ? e.match : [];
    const match = rawMatch.filter((m): m is string => typeof m === "string" && m.length > 0);
    const rawTiers = Array.isArray(e.tiers) ? e.tiers : [];
    if (!match.length || match.length !== rawMatch.length || !rawTiers.length) return null;
    const tiers: Tier[] = [];
    for (const [i, rt] of rawTiers.entries()) {
      const t = record(rt),
        input = price(t.input),
        output = price(t.output),
        cachedInput = t.cachedInput == null ? null : price(t.cachedInput),
        upTo = t.promptTokensUpTo == null ? null : price(t.promptTokensUpTo),
        last = i === rawTiers.length - 1,
        prev = tiers.at(-1)?.promptTokensUpTo ?? -1;
      if (input === null || output === null || (t.cachedInput != null && cachedInput === null)) return null;
      if ((t.promptTokensUpTo == null) !== last || (upTo !== null && upTo <= prev) || (t.promptTokensUpTo != null && upTo === null)) return null;
      tiers.push({ promptTokensUpTo: upTo, input, output, cachedInput });
    }
    models.push({
      key: str(e.key),
      label: str(e.label) || str(e.key),
      match,
      provider: str(e.provider),
      apiModel: str(e.apiModel),
      source: str(e.source),
      basis: e.basis === "official" ? "official" : "nearest",
      note: str(e.note),
      tiers,
    });
  }
  return { checked: str(b.checked), currency: str(b.currency) || "USD", unit: str(b.unit), models };
}

/** The served id as the book matches it: its last path segment, lowercase, `_` as `-`. */
export const normalizeModel = (id: string) => (id.split("/").at(-1) ?? "").toLowerCase().replaceAll("_", "-");

/** The entry whose longest match string occurs in the id; null = no official price. */
export function lookup(book: PriceBook, id: string): PriceEntry | null {
  const n = normalizeModel(id);
  let best: PriceEntry | null = null,
    len = 0;
  for (const e of book.models)
    for (const m of e.match)
      if (m.length > len && n.includes(m.toLowerCase())) {
        best = e;
        len = m.length;
      }
  return best;
}

/** One request's price: its tier is decided by its own whole prompt. */
export function requestCost(e: PriceEntry, s: TokenSplit) {
  const total = s.prompt + s.cached;
  const t = e.tiers.find((x) => x.promptTokensUpTo === null || x.promptTokensUpTo >= total) ?? e.tiers.at(-1)!;
  return (s.prompt * t.input + s.cached * (t.cachedInput ?? t.input) + s.completion * t.output) / 1e6;
}

/** A chat completion's `usage` as a split, or null when it carries no prompt count. */
export function splitOf(usage: unknown): TokenSplit | null {
  const u = record(usage);
  if (typeof u.prompt_tokens !== "number") return null;
  const prompt = count(u.prompt_tokens),
    cached = Math.min(prompt, count(record(u.prompt_tokens_details).cached_tokens));
  return { prompt: prompt - cached, cached, completion: count(u.completion_tokens) };
}

type Billed = { model?: string; paid?: string; billing?: TokenSplit[]; usage?: Record<string, unknown> };

/** A message's requests: every one it recorded, else (a chat saved before) the last one its `usage` reported. */
export function messageRequests(m: Billed): TokenSplit[] {
  if (Array.isArray(m.billing)) return m.billing.map((s) => ({ prompt: count(s?.prompt), cached: count(s?.cached), completion: count(s?.completion) }));
  const one = splitOf(m.usage);
  return one ? [one] : [];
}

const zero = (): Totals => ({ requests: 0, prompt: 0, cached: 0, completion: 0, cost: 0 });
function add(t: Totals, s: TokenSplit, cost: number) {
  t.requests++;
  t.prompt += s.prompt;
  t.cached += s.cached;
  t.completion += s.completion;
  t.cost += cost;
}

/**
 * Where a reply saved without a model ran, from its chat's model id: the model list's word for it, else an `@` suffix
 * no listed LAN peer answers to is a provider; with no list such a suffix is unknown.
 */
function fallbackOf(id: string, models: Model[] | null): { paid?: string; unverified?: boolean } {
  const listed = models?.find((m) => m.id === id);
  if (listed) return listed.provider ? { paid: listed.provider } : {};
  const at = id.lastIndexOf("@");
  const suffix = at < 0 ? "" : id.slice(at + 1);
  if (!suffix) return {};
  if (!models) return { unverified: true };
  return models.some((m) => m.lanPeer === suffix) ? {} : { paid: suffix };
}

/**
 * A chat's requests per model (a message without a model ran on the chat's), priced by `book` when there is one. A LAN
 * peer runs on the user's own hardware and is priced like this server; a paid provider's requests are never a saving
 * and stay out of the total. `models` is the chat's server's model list, null while unknown.
 */
export function chatSavings(messages: Billed[], chatModel: string, book: PriceBook | null, models: Model[] | null = null) {
  const rows = new Map<string, SavingsRow>();
  const total = zero();
  const fallback = fallbackOf(chatModel, models);
  for (const m of messages) {
    const model = m.model || chatModel,
      { paid, unverified } = m.model ? { paid: m.paid, unverified: false } : fallback,
      key = (paid ? "paid:" : unverified ? "unverified:" : "") + model;
    for (const s of messageRequests(m)) {
      let row = rows.get(key);
      if (!row)
        rows.set(
          key,
          (row = paid ? { key, model, entry: null, paid, ...zero() } : unverified ? { key, model, entry: null, unverified, ...zero() } : { key, model, entry: book ? lookup(book, model) : null, ...zero() }),
        );
      const cost = row.entry ? requestCost(row.entry, s) : 0;
      add(row, s, cost);
      if (!paid && !unverified) add(total, s, cost);
    }
  }
  return { rows: [...rows.values()].sort((a, b) => b.cost - a.cost || b.requests - a.requests || a.model.localeCompare(b.model)), total };
}

export type UsageReport = { since: string | null; updated: string; checked: string; currency: string; rows: SavingsRow[]; total: Totals; unpriced: number };

/** The server's `/v1/usage`, its rows carrying their price entry as the book they were rendered with describes it. */
export function parseUsage(value: unknown): UsageReport | null {
  const u = record(value);
  if (u.version !== 1 || !Array.isArray(u.models)) return null;
  const rows: SavingsRow[] = [];
  for (const raw of u.models) {
    const r = record(raw);
    if (typeof r.model !== "string" || !r.model) continue;
    rows.push({
      key: r.model,
      model: r.model,
      entry:
        r.priced === true
          ? {
              key: "",
              label: str(r.label) || r.model,
              match: [],
              provider: str(r.provider),
              apiModel: str(r.apiModel),
              source: str(r.source),
              basis: r.basis === "official" ? "official" : "nearest",
              note: str(r.note),
              tiers: [],
            }
          : null,
      requests: count(r.requests),
      prompt: count(r.promptTokens),
      cached: count(r.cachedTokens),
      completion: count(r.completionTokens),
      cost: price(r.cost) ?? 0,
    });
  }
  const t = record(u.totals);
  return {
    since: typeof u.since === "string" ? u.since : null,
    updated: str(u.updated),
    checked: str(u.checked),
    currency: str(u.currency) || "USD",
    rows,
    total: { requests: count(t.requests), prompt: count(t.promptTokens), cached: count(t.cachedTokens), completion: count(t.completionTokens), cost: price(t.cost) ?? 0 },
    unpriced: count(t.unpricedRequests),
  };
}

export async function fetchPrices(client: Client, signal?: AbortSignal) {
  return parseBook(await client.json("/v1/usage/prices", { signal, timeoutMs: 5000 }));
}

export async function fetchUsage(client: Client, signal?: AbortSignal) {
  return parseUsage(await client.json("/v1/usage", { signal, timeoutMs: 5000 }));
}

/** One Mac in `/v1/usage/lan`: what it saved, or why it is not in the sum. */
export type LanMac = { name: string; self: boolean; cost: number | null; why: string; same: string };

/** The server answers `/v1/usage/lan` only to a page it serves at a loopback name. */
export const lanScopeAvailable = (hostname: string) => ["localhost", "127.0.0.1", "[::1]"].includes(hostname);
export type LanUsage = UsageReport & { macs: LanMac[] };

/** `/v1/usage/lan`: the combined report, and a line per Mac (this one first). */
export async function fetchLanUsage(client: Client, signal?: AbortSignal): Promise<LanUsage | null> {
  const u = record(await client.json("/v1/usage/lan", { signal, timeoutMs: 8000 }));
  const combined = parseUsage(u.combined);
  if (!combined || !Array.isArray(u.servers)) return null;
  const macs = u.servers.map(record).map((m) => ({ name: str(m.name), self: m.self === true, cost: parseUsage(m.report)?.total.cost ?? null, why: str(m.unavailable), same: str(m.sameTallyAs) }));
  return { ...combined, macs };
}

/** Money at the precision a small saving needs: cents from one cent up, four places below, a floor under that. */
export function usd(x: number, currency = "USD", lang = "en") {
  const code = /^[A-Z]{3}$/.test(currency) ? currency : "USD";
  const f = (n: number, d: number) => new Intl.NumberFormat(lang, { style: "currency", currency: code, minimumFractionDigits: d, maximumFractionDigits: d }).format(n);
  if (!(x > 0)) return f(0, 2);
  if (x >= 0.01) return f(x, 2);
  if (x >= 0.0001) return f(x, 4);
  return "<" + f(0.0001, 4);
}

/** A source link is shown only for an http(s) address. */
export const safeSource = (url: string) => (/^https?:\/\//i.test(url) ? url : "");
