<script lang="ts">
  import Dialog from "../../components/Dialog.svelte";
  import SavingsTable from "../../components/SavingsTable.svelte";
  import { usd } from "../../lib/core/savings";
  import { getApp } from "../../lib/app.svelte";
  import { t } from "../../lib/i18n/i18n";
  import { language } from "../../lib/i18n/language.svelte";

  let { onclose }: { onclose: () => void } = $props();
  const chat = getApp().chat;
  const model = chat.model;
  const message = [...chat.c.active.messages].reverse().find((m) => m.role === "assistant" && m.usage);
  const usage = message?.usage;
  const number = (value: unknown) => (typeof value === "number" && Number.isFinite(value) ? value.toLocaleString() : t("Not reported"));
  const total = typeof usage?.total_tokens === "number" ? usage.total_tokens : null;
  const savings = $derived(chat.savings);
  $effect(() => void chat.loadPrices());
</script>

<Dialog title={t("Context window")} {onclose}>
  {#snippet children()}
    <p>{model?.id}</p>
    <dl class="context-stats">
      <dt>{t("Prompt")}</dt>
      <dd>{number(usage?.prompt_tokens)}</dd>
      <dt>{t("Used")}</dt>
      <dd>{number(total)}</dd>
      <dt>{t("Context size")}</dt>
      <dd>{number(model?.contextLength)}</dd>
      <dt>{t("Remaining")}</dt>
      <dd>{number(total !== null && model?.contextLength ? Math.max(0, model.contextLength - total) : null)}</dd>
      <dt>{t("Decode speed")}</dt>
      <dd>{message?.tokensPerSecond ? number(message.tokensPerSecond) + " tok/sec" : t("Not reported")}</dd>
    </dl>
    <p>{t("Reported by the last completed request; includes no estimate for your draft.")}</p>
    <h3 class="savings-title">{t("Estimated API cost of this chat as it stands")}</h3>
    {#if savings.rows.length}
      <p class="savings-headline" id="chat-savings-total"><strong>{chat.prices ? usd(savings.total.cost, chat.prices.currency, language.current) : "—"}</strong> {t("at official API prices, saved by running locally")}</p>
      <SavingsTable id="chat-savings" label={t("Estimated API cost of this chat")} rows={savings.rows} total={savings.total} priced={!!chat.prices} currency={chat.prices?.currency} />
      <p class="section-description">
        {chat.prices
          ? t("Prices per 1M tokens, checked %@. Prompt counts uncached tokens; Generated includes reasoning.", [chat.prices.checked]) +
            " " +
            t("An older reply counts only its last request, at the chat's current model.")
          : t("This server publishes no price book, so only tokens are shown.")}
      </p>
    {:else}
      <p class="section-description">{t("No completed requests in this chat yet.")}</p>
    {/if}
  {/snippet}
</Dialog>
