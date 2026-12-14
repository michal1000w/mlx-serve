<script lang="ts">
  import { fmt } from "../lib/format";
  import { safeSource, usd, type SavingsRow, type Totals } from "../lib/core/savings";
  import { t } from "../lib/i18n/i18n";
  import { language } from "../lib/i18n/language.svelte";

  // Each model's tokens and what its official API would have charged, with the price's basis and note beside it.
  let { id, label, rows, total, priced = true, currency = "USD" }: { id: string; label: string; rows: SavingsRow[]; total: Totals; priced?: boolean; currency?: string } = $props();
  const money = (x: number) => usd(x, currency, language.current);
  const name = (r: SavingsRow) => r.entry?.label || (r.model.split("/").at(-1) ?? r.model);
</script>

<!-- svelte-ignore a11y_no_noninteractive_tabindex -->
<div {id} class="monitor-table savings-table" tabindex="0" role="group" aria-label={label}>
  <table>
    <thead>
      <tr>
        <th scope="col">{t("Model")}</th>
        <th scope="col" class="num">{t("Requests")}</th>
        <th scope="col" class="num">{t("Prompt")}</th>
        <th scope="col" class="num">{t("Cached")}</th>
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
              <span class="savings-basis"><span class="savings-badge unpriced">{t("Paid provider, not a saving")}</span> {r.paid}</span>
            {:else if r.unverified}
              <span class="savings-basis"><span class="savings-badge unpriced">{t("Model list not loaded, not counted")}</span></span>
            {:else if r.entry}
              <span class="savings-basis">
                <span class="savings-badge" class:nearest={r.entry.basis === "nearest"}>{r.entry.basis === "official" ? t("Official price") : t("Nearest comparable")}</span>
                {#if safeSource(r.entry.source)}
                  <a href={safeSource(r.entry.source)} target="_blank" rel="noopener noreferrer">{[r.entry.provider, r.entry.apiModel].filter(Boolean).join(" · ")}</a>
                {:else}
                  {[r.entry.provider, r.entry.apiModel].filter(Boolean).join(" · ")}
                {/if}
              </span>
              {#if r.entry.note}<span class="savings-note">{r.entry.note}</span>{/if}
            {:else}
              <span class="savings-basis"><span class="savings-badge unpriced">{t("No official API price")}</span></span>
            {/if}
          </th>
          <td class="num">{fmt(r.requests)}</td>
          <td class="num">{fmt(r.prompt)}</td>
          <td class="num">{fmt(r.cached)}</td>
          <td class="num">{fmt(r.completion)}</td>
          <td class="num savings-cost" class:unpriced={!r.entry}>{priced && r.entry ? money(r.cost) : "—"}</td>
        </tr>
      {/each}
    </tbody>
    {#if rows.length > 1}
      <tfoot>
        <tr>
          <th scope="row">{t("Total")}</th>
          <td class="num">{fmt(total.requests)}</td>
          <td class="num">{fmt(total.prompt)}</td>
          <td class="num">{fmt(total.cached)}</td>
          <td class="num">{fmt(total.completion)}</td>
          <td class="num savings-cost">{priced ? money(total.cost) : "—"}</td>
        </tr>
      </tfoot>
    {/if}
  </table>
</div>
