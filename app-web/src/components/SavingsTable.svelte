<script lang="ts">
  import { fmt } from "../lib/format";
  import { safeSource, usd, type SavingsRow, type Totals } from "../lib/core/savings";
  import { t } from "../lib/i18n/i18n";
  import { language } from "../lib/i18n/language.svelte";

  // Each model's tokens and what its official API would have charged. The row keeps to the name and the price's basis
  // so the price column fits a dialog.
  let { id, label, rows, total, priced = true, currency = "USD" }: { id: string; label: string; rows: SavingsRow[]; total: Totals; priced?: boolean; currency?: string } = $props();
  const money = (x: number) => usd(x, currency, language.current);
  const name = (r: SavingsRow) => r.entry?.label || (r.model.split("/").at(-1) ?? r.model);
  // Short forms past five digits; the exact count is the cell's title.
  const count = (n: number) => (n < 1e5 ? fmt(n) : new Intl.NumberFormat(language.current, { notation: "compact", maximumFractionDigits: 1 }).format(n));
  // The price's API, rates, note and source, one hover away so the row stays short.
  const detail = (r: SavingsRow) => {
    const e = r.entry;
    if (!e || r.paid) return r.model;
    // A tiered price names each tier's prompt bound: "≤ 200K: …; > 200K: …" (the unbounded last tier keeps the one before).
    let up = 0;
    const rates = e.tiers
      .map((x, _, a) => (a[1] ? (x.promptTokensUpTo ? "≤ " : "> ") + count((up = x.promptTokensUpTo ?? up)) + ": " : "") + [x.input, x.cachedInput ?? x.input, x.output].map(money).join(" / "))
      .join("; ");
    return [r.model, [e.provider, e.apiModel].filter(Boolean).join(" · "), `${rates} ${t("per 1M tokens (input / cached / output)")}`, e.note, safeSource(e.source)].filter(Boolean).join("\n");
  };
</script>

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
        {@const tip = detail(r)}
        <tr>
          <th scope="row">
            <span class="savings-model" title={tip}>{name(r)}</span>
            <span class="sr-only">{tip}</span>
            {#if r.paid}
              <span class="savings-badge unpriced" title={r.paid}>{t("Paid provider, not a saving")}</span>
            {:else if r.unverified}
              <span class="savings-badge unpriced">{t("Model source unknown, not counted")}</span>
            {:else if r.entry}
              <span class="savings-badge" class:nearest={r.entry.basis === "nearest"}>{r.entry.basis === "official" ? t("Official price") : t("Nearest comparable")}</span>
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
