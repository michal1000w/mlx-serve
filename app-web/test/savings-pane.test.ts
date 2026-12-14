import { lanScopeAvailable } from "../src/lib/core/savings";
import { flushSync } from "svelte";
import { afterEach, beforeEach, describe, expect, it, onTestFinished, vi } from "vitest";
import { assertInert, HOSTILE, HOSTILE_LINE } from "./support/inert";
import { chatModel, mockApi } from "./support/mock-api";
import { mountApp } from "./support/mount";
import { setLanguage } from "../src/lib/i18n/i18n";

let ui: Awaited<ReturnType<typeof mountApp>> | undefined;
beforeEach(() => localStorage.clear());
afterEach(() => {
  ui?.unmount();
  ui = undefined;
});
const text = (el: Element | null | undefined) => el?.textContent?.replace(/\s+/g, " ").trim() ?? "";
// What a sighted reader sees: the text without the screen-reader-only copies.
const seen = (el: Element | null | undefined) => {
  const c = el?.cloneNode(true) as Element | undefined;
  c?.querySelectorAll(".sr-only").forEach((e) => e.remove());
  return text(c);
};
const done = () => vi.waitFor(() => expect(ui!.app.chat.c.run).toBeUndefined());

// The mock replies report 5 prompt and 10 completion tokens: (5*2000 + 10*1000)/1e6 = $0.02 a request.
const book = (entry: object = {}) => ({
  version: 1,
  checked: "2000-01-02",
  currency: "USD",
  unit: "per 1M tokens",
  models: [{ key: "chat", label: "Chat API", match: ["chat"], provider: "Acme", apiModel: "chat-api", source: "https://acme.test/prices", basis: "official", note: "Cached tokens count as $0.", tiers: [{ promptTokensUpTo: null, input: 2000, cachedInput: 0, output: 1000 }], ...entry }],
});

async function ask(question: string) {
  await ui!.type("#chat-input", question);
  await ui!.click("#chat-send");
  await done();
}

describe("a chat's API cost", () => {
  it("records each request with its model and shows the chat's cost by model, with the price's basis and note", async () => {
    const api = mockApi();
    api.state.prices = book();
    ui = await mountApp({ api });
    await ask("one");
    await ask("two");
    const replies = ui.app.chat.c.active.messages.filter((m) => m.role === "assistant");
    expect(replies.map((m) => [m.model, m.billing])).toEqual([
      ["m/chat", [{ prompt: 5, cached: 0, completion: 10 }]],
      ["m/chat", [{ prompt: 5, cached: 0, completion: 10 }]],
    ]);
    await vi.waitFor(() => expect(text(ui!.q("#chat-savings-chip"))).toBe("$0.04"));
    await ui.click("#chat-savings-chip");
    flushSync();
    expect(text(ui.q("#chat-savings-total"))).toContain("$0.04");
    const row = seen(ui.q("#chat-savings tbody tr"));
    expect(row).toContain("Chat API");
    expect(row).toContain("Official price");
    // The row stays short so the price column fits the dialog: the note and source are the model cell's tooltip.
    expect(row).not.toContain("Cached tokens count as $0.");
    expect(ui.q("#chat-savings tbody tr a")).toBeNull();
    expect(ui.qa("#chat-savings tbody tr td.savings-cost").map(text)).toEqual(["$0.04"]);
    expect(ui.q("#chat-savings table")!.className).toContain("savings-grid");
    // No list under the table: the API, rates, note and source are the model cell's tooltip.
    expect(ui.q("#chat-savings-prices, .savings-prices")).toBeNull();
    const tip = ui.q("#chat-savings tbody tr .savings-model")!.getAttribute("title")!;
    expect(tip).toContain("Acme · chat-api");
    expect(tip).toContain("Cached tokens count as $0.");
    expect(tip).toContain("per 1M tokens");
    // A single tier has no bound to name.
    expect(tip).not.toMatch(/[≤>]/);
    // A screen reader hears the tooltip too.
    expect(ui.q("#chat-savings tbody tr th .sr-only")!.textContent).toBe(tip);
    expect(text(ui.q(".chat-dialog"))).toContain("checked 2000-01-02");
  });

  it("names each tier's prompt bound in the tooltip's rates", async () => {
    const api = mockApi();
    api.state.prices = book({ tiers: [{ promptTokensUpTo: 200000, input: 2000, cachedInput: 0, output: 1000 }, { promptTokensUpTo: null, input: 4000, cachedInput: 0, output: 2000 }] });
    ui = await mountApp({ api });
    await ask("one");
    await ui.click("#chat-savings-chip");
    flushSync();
    const tip = ui.q("#chat-savings tbody tr .savings-model")!.getAttribute("title")!;
    expect(tip).toContain("≤ 200K: $2,000.00 / $0.00 / $1,000.00; > 200K: $4,000.00 / $0.00 / $2,000.00");
  });

  it("prices a chat saved before costs were tracked from each reply's usage, on the chat's model", async () => {
    const api = mockApi();
    api.state.prices = book({ basis: "nearest" });
    ui = await mountApp({ api });
    await ask("one");
    const reply = ui.app.chat.c.active.messages.at(-1)!;
    delete reply.billing;
    delete reply.model;
    flushSync();
    await ui.click("#chat-context");
    flushSync();
    await vi.waitFor(() => expect(text(ui!.q("#chat-savings tbody tr"))).toContain("$0.02"));
    expect(text(ui.q("#chat-savings tbody tr"))).toContain("Nearest comparable");
  });

  it("counts a paid provider's chat as money spent, not a saving", async () => {
    const api = mockApi([{ ...chatModel, id: "chat-pro@cloud", provider: "cloud", state: "remote" }]);
    api.state.prices = book();
    ui = await mountApp({ api });
    await ask("one");
    expect(ui.app.chat.c.active.messages.at(-1)).toMatchObject({ model: "chat-pro@cloud", paid: "cloud" });
    expect(ui.q("#chat-savings-chip")!.hidden).toBe(true);
    await ui.click("#chat-context");
    flushSync();
    const row = text(ui.q("#chat-savings tbody tr"));
    expect(row).toContain("Paid provider, not a saving");
    expect(row).not.toContain("Official price");
    expect(row).toMatch(/—$/);
  });

  it("never prices a reply saved before costs were tracked in a paid provider's chat", async () => {
    const api = mockApi([{ ...chatModel, id: "chat-pro@cloud", provider: "cloud", state: "remote" }]);
    api.state.prices = book();
    ui = await mountApp({ api });
    await ask("one");
    const reply = ui.app.chat.c.active.messages.at(-1)!;
    delete reply.billing;
    delete reply.model;
    delete reply.paid;
    flushSync();
    expect(ui.q("#chat-savings-chip")!.hidden).toBe(true);
    await ui.click("#chat-context");
    flushSync();
    expect(text(ui.q("#chat-savings tbody tr"))).toContain("Paid provider, not a saving");
  });

  it("opens with distinct rows when a LAN chat's old and new replies split into a paid guess and a priced row", async () => {
    const api = mockApi([{ ...chatModel, id: "m/chat@studio", lan_peer: "studio" }, { ...chatModel, id: "m/other" }]);
    api.state.prices = book();
    ui = await mountApp({ api });
    await ask("one");
    await ask("two");
    const first = ui.app.chat.c.active.messages.find((m) => m.role === "assistant")!;
    delete first.model;
    delete first.billing;
    ui.app.connection.models = ui.app.connection.models.filter((m) => !m.lanPeer);
    flushSync();
    await ui.click("#chat-context");
    flushSync();
    const rows = ui.qa("#chat-savings tbody tr").map(text);
    expect(rows).toHaveLength(2);
    expect(rows.some((r) => r.includes("Official price"))).toBe(true);
    expect(rows.some((r) => r.includes("Paid provider, not a saving"))).toBe(true);
  });

  it("prices a model a LAN peer runs like one this server runs", async () => {
    const api = mockApi([{ ...chatModel, id: "m/chat@studio", lan_peer: "studio" }]);
    api.state.prices = book();
    ui = await mountApp({ api });
    await ask("one");
    await vi.waitFor(() => expect(text(ui!.q("#chat-savings-chip"))).toBe("$0.02"));
    await ui.click("#chat-savings-chip");
    flushSync();
    expect(text(ui.q("#chat-savings tbody tr"))).toContain("Official price");
  });

  it("shows only tokens when the server publishes no price book", async () => {
    ui = await mountApp({ api: mockApi() });
    await ask("one");
    expect(ui.q("#chat-savings-chip")!.hidden).toBe(true);
    await ui.click("#chat-context");
    flushSync();
    expect(text(ui.q("#chat-savings tbody tr"))).toContain("—");
    expect(text(ui.q(".chat-dialog"))).toContain("publishes no price book");
  });
});

describe("lifetime savings in Monitoring", () => {
  const usage = (rows: object[]) => ({
    version: 1,
    since: "2000-01-01T00:00:00.000Z",
    updated: "2000-01-02T00:00:00.000Z",
    checked: "2000-01-02",
    currency: "USD",
    unit: "per 1M tokens",
    models: rows,
    totals: { requests: 5, promptTokens: 30, cachedTokens: 20, completionTokens: 9, cost: 1.5, unpricedRequests: 3 },
  });

  it("lists each model's tokens and cost, marking a model with no official price", async () => {
    const api = mockApi();
    api.state.usage = usage([
      { model: "org/acme-7b", label: "Acme 7B", priced: true, basis: "nearest", provider: "Acme", apiModel: "acme-api", source: "javascript:alert(1)", note: "Priced at the closest model.", requests: 2, promptTokens: 20, cachedTokens: 20, completionTokens: 4, cost: 1.5 },
      { model: "org/local-only", label: null, priced: false, requests: 3, promptTokens: 10, cachedTokens: 0, completionTokens: 5, cost: 0 },
    ]);
    ui = await mountApp({ hash: "#monitoring", api });
    await vi.waitFor(() => expect(ui!.qa("#monitor-savings-table tbody tr").length).toBe(2));
    expect(text(ui.q("#savings-total"))).toBe("$1.50");
    const [priced, unpriced] = ui.qa("#monitor-savings-table tbody tr").map(seen);
    expect(priced).toContain("Nearest comparable");
    expect(priced).not.toContain("Priced at the closest model.");
    expect(ui.q("#monitor-savings-table-prices")).toBeNull();
    expect(ui.qa("#monitor-savings-table tbody .savings-model").map((e) => e.getAttribute("title")).join("\n")).toContain("Priced at the closest model.");
    // Exact counts stay one hover away when a column shows them compactly.
    expect(ui.qa("#monitor-savings-table tbody tr td.num")[1]!.getAttribute("title")).toBe("20");
    expect(unpriced).toContain("No official API price");
    expect(unpriced).toMatch(/—$/);
    // A source that is not http(s) is shown as text, never linked.
    expect(ui.q("#monitor-savings-table a")).toBeNull();
    expect(ui.qa("#monitor-savings-table .savings-model").some((e) => e.getAttribute("title")!.includes("javascript:"))).toBe(false);
    expect(text(ui.q("#monitor-savings"))).toContain("3 requests ran on models with no official API price");
  });

  it("All Macs shows the LAN's combined table and a line per Mac, naming one that did not answer or repeats another", async () => {
    const api = mockApi();
    const one = (cost: number, requests: number) => ({
      ...usage([{ model: "org/acme-7b", label: "Acme 7B", priced: true, basis: "official", provider: "Acme", apiModel: "acme-api", source: "", note: "", requests, promptTokens: 1, cachedTokens: 0, completionTokens: 1, cost }]),
      totals: { requests, promptTokens: 1, cachedTokens: 0, completionTokens: 1, cost, unpricedRequests: 0 },
    });
    api.state.usage = one(1, 1);
    api.state.usageLan = {
      servers: [
        { name: "this-mac", address: null, self: true, report: one(1, 1), unavailable: null, sameTallyAs: null },
        { name: "studio", address: "10.0.0.2:11234", self: false, report: one(2, 3), unavailable: null, sameTallyAs: null },
        { name: "mini", address: "10.0.0.3:11234", self: false, report: null, unavailable: "timed out", sameTallyAs: null },
        { name: "studio-2", address: "10.0.0.2:11400", self: false, report: one(2, 3), unavailable: null, sameTallyAs: "studio" },
      ],
      combined: one(3, 4),
      unavailable: 1,
    };
    ui = await mountApp({ hash: "#monitoring", api });
    await vi.waitFor(() => expect(text(ui!.q("#savings-total"))).toBe("$1.00"));
    expect(api.requests.some((r) => r.path === "/v1/usage/lan")).toBe(false);
    ui.q<HTMLButtonElement>("#savings-scope-lan")!.click();
    flushSync();
    await vi.waitFor(() => expect(text(ui!.q("#savings-total"))).toBe("$3.00"));
    expect(text(ui.q("#monitor-savings-table tbody tr"))).toContain("Acme 7B");
    const macs = ui.qa("#savings-macs li").map(text);
    expect(macs).toHaveLength(4);
    expect(macs[1]).toContain("studio");
    expect(macs[1]).toContain("$2.00");
    expect(macs[2]).toContain("mini");
    expect(macs[2]).toContain("timed out");
    expect(macs[3]).toContain("Same tally as studio");
    ui.q<HTMLButtonElement>("#savings-scope-server")!.click();
    flushSync();
    await vi.waitFor(() => expect(text(ui!.q("#savings-total"))).toBe("$1.00"));
    expect(ui.q("#savings-macs")).toBeNull();
  });

  it("offers All Macs only on the server's own machine", () => {
    for (const h of ["localhost", "127.0.0.1", "[::1]"]) expect(lanScopeAvailable(h)).toBe(true);
    for (const h of ["192.168.1.5", "studio.local", "localhost.evil.test"]) expect(lanScopeAvailable(h)).toBe(false);
  });

  it("falls back to this server, with a note, when the LAN total is refused", async () => {
    const api = mockApi();
    api.state.usage = usage([{ model: "local", priced: false, requests: 1, promptTokens: 1, cachedTokens: 0, completionTokens: 1, cost: 0 }]);
    api.state.usageLan = "forbidden";
    ui = await mountApp({ hash: "#monitoring", api });
    await vi.waitFor(() => expect(ui!.qa("#monitor-savings-table tbody tr").length).toBe(1));
    ui.q<HTMLButtonElement>("#savings-scope-lan")!.click();
    flushSync();
    await vi.waitFor(() => expect(text(ui!.q("#monitor-savings"))).toContain("All Macs can be read only on the server's own Mac."));
    expect(ui.q("#savings-scope-server")!.getAttribute("aria-pressed")).toBe("true");
    expect(text(ui.q("#monitor-savings"))).not.toContain("Savings are unavailable");
    await vi.waitFor(() => expect(ui!.qa("#monitor-savings-table tbody tr").length).toBe(1));
  });

  it("lists each Mac even when no Mac has counted anything yet", async () => {
    const api = mockApi();
    const empty = { ...usage([]), totals: { requests: 0, cost: 0, unpricedRequests: 0 } };
    api.state.usage = empty;
    api.state.usageLan = {
      servers: [
        { name: "this-mac", address: null, self: true, report: empty, unavailable: null, sameTallyAs: null },
        { name: "mini", address: "10.0.0.3:11234", self: false, report: null, unavailable: "timed out", sameTallyAs: null },
      ],
      combined: empty,
      unavailable: 1,
    };
    ui = await mountApp({ hash: "#monitoring", api });
    await vi.waitFor(() => expect(text(ui!.q("#monitor-savings"))).toContain("Nothing counted yet"));
    ui.q<HTMLButtonElement>("#savings-scope-lan")!.click();
    flushSync();
    await vi.waitFor(() => expect(ui!.qa("#savings-macs li").length).toBe(2));
    expect(text(ui.qa("#savings-macs li")[1])).toContain("timed out");
  });

  it("shows a count of 1e5 or more compactly, its title exact", async () => {
    const api = mockApi();
    api.state.usage = usage([{ model: "org/big", label: "Big", priced: false, requests: 1, promptTokens: 123456, cachedTokens: 0, completionTokens: 99999, cost: 0 }]);
    ui = await mountApp({ hash: "#monitoring", api });
    await vi.waitFor(() => expect(ui!.qa("#monitor-savings-table tbody tr").length).toBe(1));
    const [, prompt, , generated] = ui.qa("#monitor-savings-table tbody tr td.num");
    expect([text(prompt), prompt!.getAttribute("title")]).toEqual(["123.5K", "123,456"]);
    expect([text(generated), generated!.getAttribute("title")]).toEqual(["99,999", "99,999"]);
  });

  it("says one request in the singular, and polls usage only while Monitoring is shown", async () => {
    const api = mockApi();
    api.state.usage = { ...usage([{ model: "local", priced: false, requests: 1, promptTokens: 1, cachedTokens: 0, completionTokens: 1, cost: 0 }]), totals: { requests: 1, unpricedRequests: 1 } };
    ui = await mountApp({ api });
    await new Promise((r) => setTimeout(r, 50));
    expect(api.requests.some((r) => r.path === "/v1/usage")).toBe(false);
    ui.app.go("monitoring");
    flushSync();
    await vi.waitFor(() => expect(text(ui!.q("#monitor-savings"))).toContain("1 request ran on a model with no official API price"));
    ui.app.go("chat");
    flushSync();
    const seen = api.requests.filter((r) => r.path === "/v1/usage").length;
    await new Promise((r) => setTimeout(r, 50));
    expect(api.requests.filter((r) => r.path === "/v1/usage").length).toBe(seen);
  });

  it("says nothing before the first answer, then dates the tally in the console's language", async () => {
    setLanguage("zh-Hans");
    onTestFinished(() => setLanguage("en"));
    const api = mockApi();
    api.state.usage = { ...usage([{ model: "local", priced: false, requests: 2, promptTokens: 1, cachedTokens: 0, completionTokens: 1, cost: 0 }]), since: "2000-06-15T12:00:00.000Z" };
    let answer = () => {};
    const asked = new Promise<void>((resolve) => (answer = resolve));
    const fetch = api.fetch;
    api.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      if (new URL(String(input), "http://x").pathname === "/v1/usage") await asked;
      return fetch(input, init);
    }) as typeof fetch;
    ui = await mountApp({ hash: "#monitoring", api });
    flushSync();
    expect(text(ui.q("#monitor-savings"))).not.toMatch(/unavailable|无法提供/);
    answer();
    await vi.waitFor(() => expect(ui!.qa("#monitor-savings-table tbody tr").length).toBe(1));
    expect(text(ui.q(".savings-headline"))).toContain("2000/6/15");
  });

  it("says when the server has no usage to give", async () => {
    ui = await mountApp({ hash: "#monitoring", api: mockApi() });
    await vi.waitFor(() => expect(text(ui!.q("#monitor-savings"))).toContain("unavailable"));
  });

  it("shows hostile names, notes and sources as text", async () => {
    const api = mockApi();
    api.state.usage = usage(HOSTILE.map((h, i) => ({ model: h, label: HOSTILE_LINE, priced: i % 2 === 0, basis: h, provider: h, apiModel: h, source: "https://x.test/" + h, note: h, requests: 1, promptTokens: 1, cachedTokens: 0, completionTokens: 1, cost: 0.1 })));
    api.state.prices = book({ label: HOSTILE_LINE, provider: HOSTILE[1], apiModel: HOSTILE[2], note: HOSTILE[0], source: HOSTILE[3] });
    ui = await mountApp({ hash: "#monitoring", api });
    await vi.waitFor(() => expect(ui!.qa("#monitor-savings-table tbody tr").length).toBe(HOSTILE.length));
    assertInert(ui.root, "monitoring savings");
    ui.app.go("chat");
    flushSync();
    await ask("one");
    await ui.click("#chat-context");
    flushSync();
    await vi.waitFor(() => expect(text(ui!.q("#chat-savings tbody tr"))).toContain(HOSTILE[0]));
    assertInert(document.body, "chat savings");
  });
});
