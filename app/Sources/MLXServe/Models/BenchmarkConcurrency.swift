import Foundation

/// The Agents control: how many streams a rung fires at once.
enum BenchmarkAgents {
    static let choices = [1, 2, 4, 8, 16, 32]
    static let defaultCount = 1

    static func valid(_ n: Int) -> Int { choices.contains(n) ? n : defaultCount }
}

/// One stream of a concurrent round. Times are seconds on one monotonic clock;
/// the decode rate is the server's own figure for this stream.
struct BenchmarkStreamSample: Equatable {
    var sentAt: Double
    /// nil when the stream produced no token: it has no time to first token.
    var firstTokenAt: Double?
    var lastTokenAt: Double
    var promptTokens: Int
    var cachedTokens: Int
    var completionTokens: Int
    var decodeTps: Double
}

/// What N agents at once got: the box's throughput and what each agent saw.
struct BenchmarkRoundStats: Equatable {
    var aggregateDecodeTps: Double
    var medianStreamDecodeTps: Double
    var medianTtftMs: Double
    var maxTtftMs: Double
    /// Prompt tokens served per second from the first send to the last first
    /// token, cached ones included: a shared prefix served once is the point.
    var aggregatePrefillTps: Double
    var medianCachedTokens: Double

    /// Aggregate rates are client wall clock: a server-side rate per stream
    /// cannot see the queueing that concurrency is about. nil = measured nothing.
    static func of(_ samples: [BenchmarkStreamSample]) -> BenchmarkRoundStats? {
        let answered = samples.filter { $0.firstTokenAt != nil }
        guard let start = samples.map(\.sentAt).min(),
              let end = samples.map(\.lastTokenAt).max(),
              let prefilled = answered.compactMap(\.firstTokenAt).max() else { return nil }
        let tokens = samples.reduce(0) { $0 + $1.completionTokens }
        guard end > start, tokens > 0 else { return nil }
        let served = samples.reduce(0) { $0 + $1.promptTokens }
        let ttfts = answered.map { ($0.firstTokenAt! - $0.sentAt) * 1000 }
        return BenchmarkRoundStats(
            aggregateDecodeTps: Double(tokens) / (end - start),
            medianStreamDecodeTps: BenchmarkStats.median(answered.map(\.decodeTps)),
            medianTtftMs: BenchmarkStats.median(ttfts),
            maxTtftMs: ttfts.max() ?? 0,
            aggregatePrefillTps: prefilled > start ? Double(served) / (prefilled - start) : 0,
            medianCachedTokens: BenchmarkStats.median(samples.map { Double($0.cachedTokens) }))
    }

    /// A rung's figure over its rounds, field by field.
    static func median(_ rounds: [BenchmarkRoundStats]) -> BenchmarkRoundStats? {
        guard !rounds.isEmpty else { return nil }
        func m(_ key: KeyPath<BenchmarkRoundStats, Double>) -> Double { BenchmarkStats.median(rounds.map { $0[keyPath: key] }) }
        return BenchmarkRoundStats(aggregateDecodeTps: m(\.aggregateDecodeTps),
                                   medianStreamDecodeTps: m(\.medianStreamDecodeTps),
                                   medianTtftMs: m(\.medianTtftMs), maxTtftMs: m(\.maxTtftMs),
                                   aggregatePrefillTps: m(\.aggregatePrefillTps),
                                   medianCachedTokens: m(\.medianCachedTokens))
    }
}

/// Agents sharing one long prefix (a system prompt, tool schemas, a codebase)
/// and each adding its own turn: the shape a prefix-sharing engine serves.
enum BenchmarkSharedPrefix {
    /// About 300 tokens of an agent's own work, AFTER the shared part.
    static func agentTail(agent: Int) -> String {
        let states = ["open", "blocked", "in review", "done"]
        return (0..<12).map { j in
            "Agent \(agent) worklog \(j): owns ticket A\(agent)-\((agent * 7919 + j * 104_729) % 10_000), reviews module m\((agent * 31 + j * 17) % 997), status \(states[(agent + j) % states.count])."
        }.joined(separator: "\n")
    }

    /// The longest tail any agent writes, plus its separators.
    static let tailChars = (0..<(BenchmarkAgents.choices.max() ?? 1)).map { agentTail(agent: $0).count }.max()! + 2

    /// What the filler leaves room for. The calibration fit alone sizes every
    /// rung: a rung's own fit would carry the tail into the line's slope.
    static let fixedChars = BenchmarkCorpus.rungFixedChars + tailChars

    /// The shared part carries the round, not the agent: a fresh tag per round
    /// keeps every round's prefix cold, and every agent of a round shares it.
    static func prompt(archive: String, tag: String, round: Int, agent: Int, instruction: String) -> String {
        "[probe \(tag)-r\(round)] \(archive)\n\n\(agentTail(agent: agent))\n\n\(instruction)"
    }
}

/// The Engine picker writes the same `engine` key the Model Settings sheet does.
enum BenchmarkEngine {
    /// Engines the board tells apart through the row's settings; any other
    /// (fusion, ane, plugins) would land there labelled as MLX.
    static func boardShows(_ engine: String?) -> Bool {
        engine.map { ["mlx", "mlx-gguf", "ds4", "llama"].contains($0) } ?? true
    }

    /// The entry to save for `choice` ("" = Automatic); nil when it already says so.
    static func applying(_ choice: String, to stored: ModelOverride) -> ModelOverride? {
        let wanted = choice.isEmpty ? nil : choice
        guard stored.engineChoice != wanted else { return nil }
        var next = stored
        next.engineChoice = wanted
        return next
    }

    /// The `/v1/models` row's `meta.engine`; an older server sends none.
    static func recorded(engineName: String) -> String? {
        engineName.isEmpty ? nil : engineName
    }
}
