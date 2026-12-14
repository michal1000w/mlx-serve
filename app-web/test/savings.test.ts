import { describe, expect, it } from "vitest";
import { chatSavings, lookup, messageRequests, normalizeModel, parseBook, parseUsage, requestCost, safeSource, splitOf, usd } from "../src/lib/core/savings";

const book = parseBook({
  version: 1,
  checked: "2000-01-02",
  currency: "USD",
  unit: "per 1M tokens",
  models: [
    {
      key: "acme-7b",
      label: "Acme 7B",
      match: ["acme-7b"],
      provider: "Acme",
      apiModel: "acme-api",
      source: "https://acme.test",
      basis: "official",
      note: "",
      tiers: [
        { promptTokensUpTo: 1000, input: 1, cachedInput: 0.5, output: 2 },
        { promptTokensUpTo: null, input: 10, cachedInput: null, output: 20 },
      ],
    },
    { key: "acme-7b-pro", label: "Acme Pro", match: ["acme-7b-pro"], basis: "nearest", tiers: [{ input: 3, cachedInput: null, output: 6 }] },
  ],
})!;
const entry = (tiers: unknown[], match: unknown[] = ["x"]) => ({ version: 1, models: [{ key: "x", match, tiers }] });

describe("price book", () => {
  it("refuses, as the server does, anything but a version-1 book whose every entry can price", () => {
    expect(parseBook({ version: 2, models: [] })).toBeNull();
    expect(parseBook("nope")).toBeNull();
    expect(book.models.map((m) => m.key)).toEqual(["acme-7b", "acme-7b-pro"]);
    expect(parseBook(entry([{ input: 1, output: 1 }]))).not.toBeNull();
    for (const bad of [
      entry([]),
      entry([{ input: -1, output: 1 }]),
      entry([{ input: 1, cachedInput: -1, output: 1 }]),
      entry([{ input: 1, output: 1 }], []),
      entry([{ input: 1, output: 1 }], [""]),
      entry([{ promptTokensUpTo: 10, input: 1, output: 1 }]),
      entry([{ promptTokensUpTo: 10, input: 1, output: 1 }, { promptTokensUpTo: 10, input: 1, output: 1 }, { input: 1, output: 1 }]),
      entry([{ input: 1, output: 1 }, { promptTokensUpTo: 10, input: 1, output: 1 }]),
    ])
      expect(parseBook(bad)).toBeNull();
  });
  it("matches the longest string on the id's last segment, lowercase with _ as -", () => {
    expect(normalizeModel("org/ACME_7B-4bit")).toBe("acme-7b-4bit");
    expect(lookup(book, "org/Acme_7B-4bit")?.key).toBe("acme-7b");
    expect(lookup(book, "mlx/acme-7b-pro-8bit")?.key).toBe("acme-7b-pro");
    expect(lookup(book, "acme-7b/other")).toBeNull();
    expect(lookup(book, "local-model")).toBeNull();
  });
  it("prices a request by its own whole prompt's tier; a null cached price is the input price", () => {
    const acme = lookup(book, "acme-7b")!;
    expect(requestCost(acme, { prompt: 600, cached: 400, completion: 100 })).toBeCloseTo((600 + 200 + 200) / 1e6, 12);
    expect(requestCost(acme, { prompt: 601, cached: 400, completion: 100 })).toBeCloseTo((6010 + 4000 + 2000) / 1e6, 12);
    expect(requestCost(lookup(book, "acme-7b-pro")!, { prompt: 100, cached: 200, completion: 10 })).toBeCloseTo((900 + 60) / 1e6, 12);
  });
});

describe("a chat's savings", () => {
  it("reads a usage block's split and a message's recorded requests, old ones from usage", () => {
    expect(splitOf({ prompt_tokens: 10, completion_tokens: 3, prompt_tokens_details: { cached_tokens: 4 } })).toEqual({ prompt: 6, cached: 4, completion: 3 });
    expect(splitOf({ completion_tokens: 3 })).toBeNull();
    expect(messageRequests({ usage: { prompt_tokens: 5, completion_tokens: 1 } })).toEqual([{ prompt: 5, cached: 0, completion: 1 }]);
    expect(messageRequests({ billing: [{ prompt: 1, cached: 2, completion: 3 }, { prompt: -1, cached: NaN, completion: 2 } as never] })).toEqual([
      { prompt: 1, cached: 2, completion: 3 },
      { prompt: 0, cached: 0, completion: 2 },
    ]);
    expect(messageRequests({})).toEqual([]);
  });
  it("adds each request per model, the chat's model for a message without one, and prices only what the book knows", () => {
    const s = chatSavings(
      [
        { billing: [{ prompt: 100, cached: 0, completion: 10 }, { prompt: 50, cached: 50, completion: 5 }] },
        { model: "org/local-model", usage: { prompt_tokens: 7, completion_tokens: 2 } },
        { usage: { completion_tokens: 2 } },
      ],
      "org/acme-7b-4bit",
      book,
    );
    expect(s.rows.map((r) => [r.model, r.requests, r.prompt, r.cached, r.completion])).toEqual([
      ["org/acme-7b-4bit", 2, 150, 50, 15],
      ["org/local-model", 1, 7, 0, 2],
    ]);
    expect(s.rows[0]!.cost).toBeCloseTo((100 + 20 + 50 + 25 + 10) / 1e6, 12);
    expect(s.rows[1]!.entry).toBeNull();
    expect(s.total.requests).toBe(3);
    expect(s.total.cost).toBeCloseTo(s.rows[0]!.cost, 12);
    expect(chatSavings([{ billing: [{ prompt: 1, cached: 0, completion: 0 }] }], "acme-7b", null).rows[0]!.entry).toBeNull();
  });
  it("never prices an old reply with no model in a provider chat, from the model list or, without one, its @ suffix", () => {
    const old = [{ usage: { prompt_tokens: 100, completion_tokens: 10 } }];
    const models = [
      { id: "org/acme-7b@cloud", capabilities: ["chat"], meta: {}, provider: "cloud" },
      { id: "org/acme-7b@studio", capabilities: ["chat"], meta: {}, lanPeer: "studio" },
      { id: "org/acme-7b", capabilities: ["chat"], meta: {} },
    ];
    const listed = chatSavings(old, "org/acme-7b@cloud", book, models);
    expect(listed.rows[0]).toMatchObject({ paid: "cloud", entry: null, cost: 0 });
    expect(listed.total).toMatchObject({ requests: 0, prompt: 0, completion: 0, cost: 0 });
    // Without the list an @ suffix may be a provider or a LAN peer: unpriced, unnamed, never a saving.
    const unknown = chatSavings(old, "org/acme-7b@cloud", book, null);
    expect(unknown.rows[0]).toMatchObject({ unverified: true, entry: null, cost: 0 });
    expect(unknown.rows[0]!.paid).toBeUndefined();
    expect(unknown.total.requests).toBe(0);
    // Rows carry their own key: the same model can be both a guess and a recorded reply.
    const both = chatSavings([...old, { model: "org/acme-7b@cloud", billing: [{ prompt: 1, cached: 0, completion: 0 }] }], "org/acme-7b@cloud", book, null);
    expect(new Set(both.rows.map((r) => r.key)).size).toBe(2);
    expect(chatSavings(old, "org/acme-7b@studio", book, models).rows[0]!.entry?.key).toBe("acme-7b");
    expect(chatSavings(old, "org/acme-7b", book, null).rows[0]!.entry?.key).toBe("acme-7b");
  });
  it("prices a LAN peer's model as a saving and never a paid provider's", () => {
    const s = chatSavings(
      [
        { model: "org/acme-7b-4bit@studio", billing: [{ prompt: 100, cached: 0, completion: 0 }] },
        { model: "acme-7b@acme-cloud", paid: "acme-cloud", billing: [{ prompt: 1000, cached: 0, completion: 10 }] },
      ],
      "x",
      book,
    );
    const peer = s.rows.find((r) => r.model.endsWith("@studio"))!,
      paid = s.rows.find((r) => r.paid)!;
    expect(peer.entry?.key).toBe("acme-7b");
    expect(peer.cost).toBeCloseTo(100 / 1e6, 12);
    expect(paid).toMatchObject({ model: "acme-7b@acme-cloud", paid: "acme-cloud", entry: null, cost: 0, requests: 1 });
    expect(s.total.cost).toBeCloseTo(peer.cost, 12);
    expect([s.total.requests, s.total.prompt]).toEqual([1, 100]);
  });
});

describe("lifetime usage", () => {
  it("reads the server's body, keeping unpriced rows apart and refusing other versions", () => {
    const r = parseUsage({
      version: 1,
      since: "2000-01-01T00:00:00.000Z",
      updated: "2000-01-02T00:00:00.000Z",
      checked: "2000-01-02",
      currency: "USD",
      models: [
        { model: "org/acme-7b", label: "Acme 7B", priced: true, basis: "official", provider: "Acme", apiModel: "acme-api", source: "https://acme.test", note: null, requests: 2, promptTokens: 10, cachedTokens: 5, completionTokens: 3, cost: 0.5 },
        { model: "local", priced: false, requests: 1, promptTokens: "x" },
        { priced: true },
      ],
      totals: { requests: 3, promptTokens: 10, cachedTokens: 5, completionTokens: 3, cost: 0.5, unpricedRequests: 1 },
    })!;
    expect(r.rows).toHaveLength(2);
    expect(r.rows[0]!.entry?.label).toBe("Acme 7B");
    expect(r.rows[1]).toMatchObject({ model: "local", entry: null, requests: 1, prompt: 0 });
    expect(r.unpriced).toBe(1);
    expect(r.total.cost).toBe(0.5);
    expect(parseUsage({ version: 2, models: [] })).toBeNull();
  });
});

describe("formatting", () => {
  it("shows cents from one cent up, four places below and a floor under that, in the book's currency", () => {
    expect(usd(0)).toBe("$0.00");
    expect(usd(-1)).toBe("$0.00");
    expect(usd(1234.567)).toBe("$1,234.57");
    expect(usd(0.0042)).toBe("$0.0042");
    expect(usd(0.00001)).toBe("<$0.0001");
    expect(usd(1234.567, "EUR", "en")).toBe("€1,234.57");
    expect(usd(2, "USD", "zh-Hans")).toBe("US$2.00");
    expect(usd(2, "not a currency", "en")).toBe("$2.00");
  });
  it("links only an http(s) source", () => {
    expect(safeSource("https://acme.test/p")).toBe("https://acme.test/p");
    expect(safeSource("javascript:alert(1)")).toBe("");
  });
});
