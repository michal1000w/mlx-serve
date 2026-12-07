import XCTest
@testable import MLXCore

/// Several agents at once: the round math, the agents control, the engine
/// choice, and the wire rules that keep multi-agent rows off the board.
final class BenchmarkConcurrencyTests: XCTestCase {

    private func sample(sent: Double, first: Double?, last: Double, prompt: Int = 1000, cached: Int = 0,
                        completion: Int = 100, decode: Double = 50) -> BenchmarkStreamSample {
        BenchmarkStreamSample(sentAt: sent, firstTokenAt: first, lastTokenAt: last, promptTokens: prompt,
                              cachedTokens: cached, completionTokens: completion, decodeTps: decode)
    }

    func testAgentChoicesAreThePowersOfTwoUpTo32WithOneAsTheDefault() {
        XCTAssertEqual(BenchmarkAgents.choices, [1, 2, 4, 8, 16, 32])
        XCTAssertEqual(BenchmarkAgents.defaultCount, 1)
        XCTAssertEqual(BenchmarkAgents.valid(3), 1, "a stored value off the list falls back to one agent")
        XCTAssertEqual(BenchmarkAgents.valid(16), 16)
    }

    func testARoundAggregatesOverTheWallFromFirstSendToLastToken() throws {
        let round = try XCTUnwrap(BenchmarkRoundStats.of([
            sample(sent: 0.0, first: 0.5, last: 2.0, completion: 100, decode: 40),
            sample(sent: 0.1, first: 1.0, last: 4.0, completion: 300, decode: 60),
            sample(sent: 0.2, first: 0.3, last: 3.0, completion: 200, decode: 50),
        ]))
        XCTAssertEqual(round.aggregateDecodeTps, 600 / 4.0, accuracy: 1e-9)
        XCTAssertEqual(round.medianStreamDecodeTps, 50, accuracy: 1e-9)
        // Client-observed TTFTs: 500, 900, 100 ms.
        XCTAssertEqual(round.medianTtftMs, 500, accuracy: 1e-6)
        XCTAssertEqual(round.maxTtftMs, 900, accuracy: 1e-6)
        // 3000 prompt tokens served between the first send and the last first token.
        XCTAssertEqual(round.aggregatePrefillTps, 3000 / 1.0, accuracy: 1e-6)
    }

    func testPromptRateCountsServedTokensAndReportsTheCachedShare() throws {
        let round = try XCTUnwrap(BenchmarkRoundStats.of([
            sample(sent: 0, first: 1, last: 2, prompt: 1000, cached: 0),
            sample(sent: 0, first: 1, last: 2, prompt: 1000, cached: 700),
            sample(sent: 0, first: 1, last: 2, prompt: 1000, cached: 800),
        ]))
        XCTAssertEqual(round.aggregatePrefillTps, 3000, accuracy: 1e-6, "a shared prefix served from cache is served")
        XCTAssertEqual(round.medianCachedTokens, 700)
    }

    func testAStreamThatNeverProducedATokenHasNoFirstTokenTime() throws {
        let round = try XCTUnwrap(BenchmarkRoundStats.of([
            sample(sent: 0, first: 0.5, last: 2, completion: 100),
            sample(sent: 0, first: nil, last: 9, completion: 0),
        ]))
        XCTAssertEqual(round.medianTtftMs, 500, accuracy: 1e-6)
        XCTAssertEqual(round.maxTtftMs, 500, accuracy: 1e-6, "no token is not a slow token")
        XCTAssertNil(BenchmarkRoundStats.of([sample(sent: 0, first: nil, last: 1, completion: 0)]))
    }

    func testAnEmptyOrZeroLengthRoundMeasuredNothing() {
        XCTAssertNil(BenchmarkRoundStats.of([]))
        XCTAssertNil(BenchmarkRoundStats.of([sample(sent: 1, first: 1, last: 1)]))
        XCTAssertNil(BenchmarkRoundStats.of([sample(sent: 0, first: 1, last: 2, completion: 0)]))
        XCTAssertNil(BenchmarkRoundStats.of([sample(sent: 0, first: 1, last: 2, completion: 0)]))
    }

    func testRoundsCombineFieldByFieldThroughTheMedian() throws {
        let a = BenchmarkRoundStats(aggregateDecodeTps: 100, medianStreamDecodeTps: 20, medianTtftMs: 300,
                                    maxTtftMs: 900, aggregatePrefillTps: 4000, medianCachedTokens: 0)
        let b = BenchmarkRoundStats(aggregateDecodeTps: 120, medianStreamDecodeTps: 30, medianTtftMs: 500,
                                    maxTtftMs: 700, aggregatePrefillTps: 6000, medianCachedTokens: 2000)
        let m = try XCTUnwrap(BenchmarkRoundStats.median([a, b]))
        XCTAssertEqual(m.aggregateDecodeTps, 110)
        XCTAssertEqual(m.medianStreamDecodeTps, 25)
        XCTAssertEqual(m.medianTtftMs, 400)
        XCTAssertEqual(m.maxTtftMs, 800)
        XCTAssertEqual(m.aggregatePrefillTps, 5000)
        XCTAssertEqual(m.medianCachedTokens, 1000)
        XCTAssertNil(BenchmarkRoundStats.median([]))
    }

    func testEachAgentsPromptIsUniqueAtItsStart() {
        let prompts = (0..<4).map { BenchmarkCorpus.prompt(archive: "A", tag: "t", seq: 10 + $0, instruction: "I") }
        XCTAssertEqual(Set(prompts.map { $0.prefix(16) }).count, 4)
    }

    func testSharedPrefixPromptsShareTheArchiveAndDifferOnlyInTheirAgentTail() {
        let archive = BenchmarkCorpus.buildCodeContextWithConstant(bytes: 4096)
        let round = (0..<4).map {
            BenchmarkSharedPrefix.prompt(archive: archive, tag: "t", round: 3, agent: $0, instruction: "I")
        }
        let shared = "[probe t-r3] " + archive
        XCTAssertTrue(round.allSatisfy { $0.hasPrefix(shared) })
        XCTAssertEqual(Set(round).count, 4, "each agent has its own turn")
        XCTAssertEqual(Set(round.map { $0.dropFirst(shared.count).prefix(24) }).count, 4,
                       "agents diverge right after the shared part")
        let next = BenchmarkSharedPrefix.prompt(archive: archive, tag: "t", round: 4, agent: 0, instruction: "I")
        XCTAssertNotEqual(next.prefix(16), round[0].prefix(16), "a new round reuses nothing from the last")
    }

    func testTheAgentTailIsAboutThreeHundredTokensAndFitsTheBudget() {
        let tails = BenchmarkAgents.choices.map { BenchmarkSharedPrefix.agentTail(agent: $0 - 1) }
        for tail in tails {
            XCTAssertGreaterThan(Double(tail.count) / BenchmarkCorpus.bytesPerToken, 200)
            XCTAssertLessThan(Double(tail.count) / BenchmarkCorpus.bytesPerToken, 450)
            XCTAssertLessThanOrEqual(tail.count, BenchmarkSharedPrefix.tailChars)
        }
    }

    // MARK: - Engine

    func testPickingAnEngineWritesItAndClearsTheOlderAneSwitch() throws {
        var stored = ModelOverride(ctxSize: 32768)
        stored.ane = true
        let next = try XCTUnwrap(BenchmarkEngine.applying("fusion", to: stored))
        XCTAssertEqual(next.engine, "fusion")
        XCTAssertNil(next.ane)
        XCTAssertEqual(next.ctxSize, 32768, "other settings ride along untouched")
    }

    func testAutomaticClearsTheEngineAndAnUnchangedChoiceAppliesNothing() throws {
        var stored = ModelOverride()
        stored.engine = "ane"
        XCTAssertNil(try XCTUnwrap(BenchmarkEngine.applying("", to: stored)).engine)
        XCTAssertNil(BenchmarkEngine.applying("ane", to: stored), "no write, no reload")
        XCTAssertNil(BenchmarkEngine.applying("", to: ModelOverride()))
    }

    func testOnlyEnginesTheBoardCanTellApartAreShared() {
        XCTAssertTrue(row(agents: nil, engine: nil).isShareable)
        XCTAssertTrue(row(agents: nil, engine: "mlx").isShareable)
        XCTAssertTrue(row(agents: nil, engine: "ds4").isShareable, "the board chips ds4 from the settings")
        XCTAssertFalse(row(agents: nil, engine: "fusion").isShareable, "it would land on the board as MLX")
        XCTAssertFalse(row(agents: nil, engine: "ane").isShareable)
    }

    func testTheRecordedEngineIsTheRowsEngineOrNothing() {
        XCTAssertEqual(BenchmarkEngine.recorded(engineName: "fusion"), "fusion")
        XCTAssertNil(BenchmarkEngine.recorded(engineName: ""))
    }

    // MARK: - Rows

    private func row(agents: Int?, engine: String? = nil) -> BenchmarkResult {
        var r = BenchmarkResult(sessionId: "s", suiteId: "ctx-v1-4k", modelId: "m", engineVersion: "1",
                                prefillTps: 900, decodeTps: 40, ttftMs: 200, promptTokens: 4096,
                                completionTokens: 192, runs: 2, spreadPercent: 1,
                                hardware: BenchmarkHardware(chip: "Apple M4 Max", gpuCores: 40, ramGB: 128,
                                                            osVersion: "27.0", onBattery: false),
                                targetTokens: 4096, settings: ["kv_quant": "8"])
        r.agents = agents
        r.engine = engine
        r.aggregateDecodeTps = agents.map { _ in 160 }
        return r
    }

    func testAMultiAgentRowStaysOnThisMac() {
        XCTAssertTrue(row(agents: nil).isShareable)
        XCTAssertTrue(row(agents: 1).isShareable)
        XCTAssertFalse(row(agents: 4).isShareable, "a concurrent figure has no column on the single-stream board")
        XCTAssertTrue(row(agents: 4).isPublishable, "it still measured something, so the run keeps it")
        XCTAssertEqual(BenchmarkStore.unsent([row(agents: 4)], defaults: UserDefaults(suiteName: #function)!).count, 0)
    }

    func testTheCommunityRowCarriesNoFieldTheDatabaseRulesRefuse() throws {
        let data = try BenchmarkStore.encoder.encode(row(agents: 1, engine: "fusion").communityRow)
        let keys = Set(try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any]).keys)
        for local in ["agents", "engine", "aggregateDecodeTps", "aggregatePrefillTps", "maxTtftMs",
                      "sharedPrefix", "cachedPromptTokens"] {
            XCTAssertFalse(keys.contains(local), "\(local) would trip the rules' $other: false")
        }
    }

    func testOlderHistoryDecodesAsOneAgentAndNewFieldsRoundTrip() throws {
        let old = try BenchmarkStore.encoder.encode(row(agents: nil))
        let back = try BenchmarkStore.decoder.decode(BenchmarkResult.self, from: old)
        XCTAssertEqual(back.agentCount, 1)
        XCTAssertNil(back.engine)

        var multi = row(agents: 8, engine: "mlx")
        multi.maxTtftMs = 1234
        multi.sharedPrefix = true
        multi.cachedPromptTokens = 3800
        let again = try BenchmarkStore.decoder.decode(BenchmarkResult.self, from: BenchmarkStore.encoder.encode(multi))
        XCTAssertEqual(again.agentCount, 8)
        XCTAssertEqual(again.engine, "mlx")
        XCTAssertEqual(again.aggregateDecodeTps, 160)
        XCTAssertEqual(again.maxTtftMs, 1234)
        XCTAssertEqual(again.sharedPrefix, true)
        XCTAssertEqual(again.cachedPromptTokens, 3800)
    }

    func testASessionReportsItsAgentsAndEngine() {
        let s = BenchmarkSession(id: "s", rungs: [row(agents: 4, engine: "fusion")])
        XCTAssertEqual(s.agents, 4)
        XCTAssertEqual(s.engine, "fusion")
        XCTAssertEqual(BenchmarkSession(id: "s", rungs: [row(agents: nil)]).agents, 1)
    }

    func testTheRungTableSwapsMaxForTotalOnAMultiAgentRun() {
        let single = BenchmarkRungTable.rows([row(agents: nil)])
        XCTAssertFalse(single[0].isMultiAgent)
        let multi = BenchmarkRungTable.rows([row(agents: 4)])
        XCTAssertTrue(multi[0].isMultiAgent)
        XCTAssertEqual(multi[0].ceilingDecodeTps, 160, "the second decode column is the aggregate")
        XCTAssertNil(multi[0].cachedTokens)
        var shared = row(agents: 4)
        shared.sharedPrefix = true
        shared.cachedPromptTokens = 3800
        XCTAssertEqual(BenchmarkRungTable.rows([shared])[0].cachedTokens, 3800)
    }

    func testTheSharedPromptBudgetsItsAgentTailOutOfTheFiller() {
        XCTAssertEqual(BenchmarkSharedPrefix.fixedChars, BenchmarkCorpus.rungFixedChars + BenchmarkSharedPrefix.tailChars)
    }
}
