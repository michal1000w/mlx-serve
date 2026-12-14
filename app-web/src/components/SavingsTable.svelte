<script lang="ts">
  import { fmt } from "../lib/format";
  import { safeSource, usd, type PriceEntry, type SavingsRow, type Totals } from "../lib/core/savings";
  import { t } from "../lib/i18n/i18n";
  import { language } from "../lib/i18n/language.svelte";

  // Each model's tokens and what its official API would have charged. The row keeps to the name and the price's basis
  // so the price column fits a dialog; the source and note of each price used are listed under the table.
  let { id, label, rows, total, priced = true, currency = "USD" }: { id: string; label: string; rows: SavingsRow[]; total: Totals; priced?: boolean; currency?: string } = $props();
  const money = (x: number) => usd(x, currency, language.current);
  const name = (r: SavingsRow) => r.entry?.label || (r.model.split("/").at(-1) ?? r.model);
  // Short forms past five digits; the exact count is the cell's title.
  const count = (n: number) => (n < 1e5 ? fmt(n) : new Intl.NumberFormat(language.current, { notation: "compact", maximumFractionDigits: 1 }).format(n));
  const used = $derived([...new Map(rows.flatMap((r) => (r.entry && !r.paid ? [[`${r.entry.label}|${r.entry.provider}|${r.entry.apiModel}`, r.entry] as const] : []))).values()]);
</script>

{#snippet basis(e: PriceEntry)}
  <span class="savings-badge" class:nearest={e.basis === "nearest"}>{e.basis === "official" ? t("Official price") : t("Nearest comparable")}</span>
{/snippet}
{#snippet cell(n: number, opt = false)}
  <td class="num" class:savings-opt={opt} title={fmt(n)}>{count(n)}</td>
{/snippet}

<!-- svelte-ignore a11y_no_noninteractive_tabindex -->
<div {id} class="monitor-table savings-table" tabindex="0" role="group" aria-label={label}>
  <table class="savings-grid">
    <thead>
      <tr>
        <th scope="col">{t("Model")}</th>
        <th scope="col" class="num savings-opt">{t("Requests")}</th>
        <th scope="col" class="num">{t("Prompt")}</th>
        <th scope="col" class="num savings-opt">{t("Cached")}</th>
        <th scope="col" class="num">{t("Generated")}</th>
        <th scope="col" class="num">{t("API price")}</th>
      </tr>
    </thead>
    <tbody>
      {#each rows as r (r.key)}
        <tr>
          <th scope="row">
            <span class="savings-model" title={r.model}>{name(r)}</span>
            {#if r.paid}
              <span class="savings-badge unpriced" title={r.paid}>{t("Paid provider, not a saving")}</span>
            {:else if r.unverified}
              <span class="savings-badge unpriced">{t("Model source unknown, not counted")}</span>
            {:else if r.entry}
              {@render basis(r.entry)}
            {:else}
              <span class="savings-badge unpriced">{t("No official API price")}</span>
            {/if}
          </th>
          {@render cell(r.requests, true)}
          {@render cell(r.prompt)}
          {@render cell(r.cached, true)}
          {@render cell(r.completion)}
          <td class="num savings-cost" class:unpriced={!r.entry}>{priced && r.entry ? money(r.cost) : "—"}</td>
        </tr>
      {/each}
    </tbody>
    {#if rows.length > 1}
      <tfoot>
        <tr>
          <th scope="row">{t("Total")}</th>
          {@render cell(total.requests, true)}
          {@render cell(total.prompt)}
          {@render cell(total.cached, true)}
          {@render cell(total.completion)}
          <td class="num savings-cost">{priced ? money(total.cost) : "—"}</td>
        </tr>
      </tfoot>
    {/if}
  </table>
</div>
{#if used.length}
  <ul id="{id}-prices" class="savings-prices" aria-label={t("Prices used")}>
    {#each used as e (`${e.label}|${e.provider}|${e.apiModel}`)}
      <li>
        <strong>{e.label}</strong>
        {@render basis(e)}
        {#if safeSource(e.source)}
          <a href={safeSource(e.source)} target="_blank" rel="noopener noreferrer">{[e.provider, e.apiModel].filter(Boolean).join(" · ")}</a>
        {:else}
          {[e.provider, e.apiModel].filter(Boolean).join(" · ")}
        {/if}
        {#if e.note}<span class="savings-note">{e.note}</span>{/if}
      </li>
    {/each}
  </ul>
{/if}
