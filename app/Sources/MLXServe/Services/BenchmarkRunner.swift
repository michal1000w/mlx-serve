import Foundation

/// Runs one climb of the context ladder against the server as configured.
///
/// The methodology (corpus, byte fit, cache-bust lead-in) lives in
/// `BenchmarkCorpus`; the settings capture in `BenchmarkSettings`. This type
/// owns the IO and the two live checks that can only be made while a run is
/// happening:
///
///  * a CODING run whose prompt hit the KV prefix cache is DISCARDED — its
///    prefill figure measured a cache lookup;
///  * the COUNTING run on the same archive is kept whatever the cache did —
///    its prefix hit is the point, it measures decode over the same prefix.
@MainActor
final class BenchmarkRunner: ObservableObject {

    enum Phase: Equatable {
        case idle
        case calibrating
        case warmup(rung: String)
        case running(rung: String, run: Int, of: Int)
        /// The first rung again, after the ladder: the drift check.
        case drift(run: Int, of: Int)
        case stopping
        case cancelled
        case done
        case failed(String)
    }

    struct Progress: Equatable {
        var completed: Int
        var total: Int
        var fraction: Double { total > 0 ? Double(completed) / Double(total) : 0 }
    }

    @Published private(set) var phase: Phase = .idle
    @Published private(set) var progress = Progress(completed: 0, total: 0)
    /// Coding runs thrown away because the prompt hit the prefix cache.
    @Published private(set) var discardedRuns = 0
    /// Rungs completed so far, so the charts fill in rung by rung.
    @Published private(set) var completedRungs: [BenchmarkResult] = []

    private let api: APIClient
    init(api: APIClient = APIClient()) { self.api = api }

    private var cancelRequested = false
    /// The concurrent round in flight: Stop cancels its streams rather than
    /// waiting out 32 of them.
    private var roundTask: Task<[BenchmarkStreamSample], Error>?

    /// Stop after the request in flight (a concurrent round stops at once).
    /// Completed rungs are kept; the drift check is skipped because a cut
    /// ladder has no "end".
    func cancel() {
        guard case .stopping = phase else {
            cancelRequested = true
            phase = .stopping
            roundTask?.cancel()
            return
        }
    }

    /// Measure the ladder. Returns one result per completed rung; a coding
    /// request that fails ends the ladder and the completed rungs are kept
    /// with the server's error surfaced through `phase`.
    func run(
        ladder: [BenchmarkSuite],
        modelId: String,
        port: UInt16,
        note: String? = nil,
        hardware: BenchmarkHardware = SystemMetrics.benchmarkHardware(),
        agents: Int = 1,
        sharedPrefix: Bool = false,
        engine: String? = nil
    ) async -> [BenchmarkResult] {
        let sessionId = UUID().uuidString
        let tag = String(UInt64(Date().timeIntervalSince1970 * 1000), radix: 36)
        var seq = 0

        discardedRuns = 0
        completedRungs = []
        cancelRequested = false
        // 1 calibration + per rung: 1 warmup + runs × (coding + counting),
        // + the first rung's runs again at the end for the drift check.
        // Several agents: one step per concurrent round, no counting, no drift.
        progress = Progress(completed: 0,
                            total: agents > 1 ? 1 + ladder.reduce(0) { $0 + $1.warmups + $1.runs }
                                : 1 + ladder.reduce(0) { $0 + $1.warmups + $1.runs * 2 }
                                + (ladder.first?.runs ?? 0))

        let props = (try? await api.fetchPropsRaw(port: port, model: modelId)) ?? [:]
        let settings = BenchmarkSettings.flatten(props: props)
        let engineVersion = settings["version"] ?? "unknown"
        let serverHardware = ServerHardwareInfo.parse(props)

        // One throwaway request in exactly the ladder's shape, generating a
        // single token, so even the first rung is sized against this tokenizer
        // instead of a guess.
        phase = .calibrating
        var fits: [BenchmarkCorpus.LadderFit] = []
        seq += 1
        let calibration = try? await request(
            archive: BenchmarkCorpus.buildCodeContextWithConstant(bytes: BenchmarkCorpus.calibrationFillerBytes),
            tag: tag, seq: seq, instruction: BenchmarkCorpus.codeInstruction,
            maxTokens: 1, model: modelId, port: port)
        if let calibration, calibration.promptTokens > 0 {
            fits.append(.init(bytes: BenchmarkCorpus.calibrationFillerBytes, tokens: calibration.promptTokens))
        }
        progress.completed += 1

        var results: [BenchmarkResult] = []
        var failure: String?
        // The first rung's archive and decode, kept for the drift re-measure.
        var firstArchive: String?
        var firstDecode: Double?

        rungs: for rung in ladder {
            if cancelRequested { break }
            let shared = agents > 1 && sharedPrefix
            let fillerBytes = BenchmarkCorpus.fillerBytesFor(
                target: rung.targetTokens, fits: fits,
                fixedChars: shared ? BenchmarkSharedPrefix.fixedChars : BenchmarkCorpus.rungFixedChars)
            let archive = BenchmarkCorpus.buildCodeContextWithConstant(bytes: fillerBytes)

            if agents > 1 {
                do {
                    guard let row = try await concurrentRung(
                        rung, agents: agents, sharedPrefix: shared, archive: archive, tag: tag, seq: &seq,
                        model: modelId, port: port)
                    else { break rungs }
                    // A shared rung's count carries the agent tail; calibration alone sizes those.
                    if !shared, row.promptTokens > 0 { fits.append(.init(bytes: fillerBytes, tokens: row.promptTokens)) }
                    var stamped = row
                    stamped.sessionId = sessionId
                    stamped.engineVersion = engineVersion
                    stamped.hardware = hardware
                    stamped.settings = settings
                    stamped.isLossy = BenchmarkSettings.isLossy(settings)
                    stamped.note = note
                    stamped.engine = engine
                    stamped.serverHardware = serverHardware
                    if stamped.isPublishable {
                        results.append(stamped)
                        completedRungs = results
                    }
                } catch {
                    if !cancelRequested { failure = error.localizedDescription }
                    break rungs
                }
                continue
            }

            for _ in 0..<rung.warmups {
                if cancelRequested { break rungs }
                seq += 1
                phase = .warmup(rung: rung.title)
                _ = try? await request(archive: archive, tag: tag, seq: seq,
                                       instruction: BenchmarkCorpus.codeInstruction,
                                       maxTokens: rung.genTokens, model: modelId, port: port)
                progress.completed += 1
            }

            var prefill: [Double] = [], decode: [Double] = [], ttft: [Double] = [], ceiling: [Double] = []
            var promptTokens = 0, completionTokens = 0
            var contextUsed = false

            for run in 0..<rung.runs {
                if cancelRequested { break rungs }
                seq += 1
                phase = .running(rung: rung.title, run: run + 1, of: rung.runs)

                let coding: APIClient.CompletionTimings
                do {
                    coding = try await request(archive: archive, tag: tag, seq: seq,
                                               instruction: BenchmarkCorpus.codeInstruction,
                                               maxTokens: rung.genTokens, model: modelId, port: port,
                                               returnsContent: true)
                } catch {
                    failure = error.localizedDescription
                    break rungs
                }
                progress.completed += 1

                if LadderSample.keep(kind: .coding, promptTokens: coding.promptTokens,
                                     cachedTokens: coding.cachedTokens,
                                     completionTokens: coding.completionTokens) {
                    prefill.append(coding.prefillTps)
                    decode.append(coding.decodeTps)
                    ttft.append(coding.ttftMs)
                    promptTokens = coding.promptTokens
                    completionTokens = coding.completionTokens
                    if BenchmarkCorpus.usedPlantedConstant(coding.content) { contextUsed = true }
                } else {
                    discardedRuns += 1
                }

                // Same archive, same tag and seq: a prefix hit by design.
                if let counting = try? await request(archive: archive, tag: tag, seq: seq,
                                                     instruction: BenchmarkCorpus.countInstruction,
                                                     maxTokens: rung.genTokens, model: modelId, port: port),
                   counting.decodeTps > 0,
                   LadderSample.keep(kind: .counting, promptTokens: counting.promptTokens,
                                     cachedTokens: counting.cachedTokens,
                                     completionTokens: counting.completionTokens) {
                    ceiling.append(counting.decodeTps)
                }
                progress.completed += 1
            }

            if promptTokens > 0 { fits.append(.init(bytes: fillerBytes, tokens: promptTokens)) }

            var row = BenchmarkResult(
                sessionId: sessionId,
                suiteId: rung.id,
                modelId: modelId,
                engineVersion: engineVersion,
                prefillTps: BenchmarkStats.median(prefill),
                decodeTps: BenchmarkStats.median(decode),
                ttftMs: BenchmarkStats.median(ttft),
                promptTokens: promptTokens,
                completionTokens: completionTokens,
                runs: decode.count,
                spreadPercent: BenchmarkStats.spreadPercent(decode),
                hardware: hardware,
                targetTokens: rung.targetTokens,
                ceilingDecodeTps: BenchmarkStats.median(ceiling),
                contextUsed: contextUsed,
                settings: settings,
                note: note
            )
            row.engine = engine
            row.serverHardware = serverHardware
            // A rung whose every coding run was discarded measured nothing.
            if row.isPublishable {
                results.append(row)
                completedRungs = results
                if firstArchive == nil { firstArchive = archive; firstDecode = row.decodeTps }
            }
        }

        // Drift: the smallest rung's coding scenario once more, minutes of
        // sustained load later, same bytes, fresh cache-bust tag. Only after
        // a ladder that ran to the end — a failed climb has no "end".
        if failure == nil, !cancelRequested, let firstArchive, let first = ladder.first {
            var again: [Double] = []
            for run in 0..<first.runs {
                seq += 1
                phase = .drift(run: run + 1, of: first.runs)
                if let t = try? await request(archive: firstArchive, tag: tag, seq: seq,
                                              instruction: BenchmarkCorpus.codeInstruction,
                                              maxTokens: first.genTokens, model: modelId, port: port),
                   LadderSample.keep(kind: .coding, promptTokens: t.promptTokens,
                                     cachedTokens: t.cachedTokens, completionTokens: t.completionTokens) {
                    again.append(t.decodeTps)
                }
                progress.completed += 1
            }
            let last = again.isEmpty ? nil : BenchmarkStats.median(again)
            if let percent = BenchmarkDrift.percent(first: firstDecode, last: last) {
                for i in results.indices {
                    results[i].driftDecodeTps = last
                    results[i].driftPercent = percent
                }
                completedRungs = results
            }
        }

        phase = failure.map { .failed($0) } ?? (cancelRequested ? .cancelled : .done)
        return results
    }

    /// One rung with `agents` streams fired together per run. Unshared, every
    /// stream gets its own seq, so no stream rides another's prefix, and a round
    /// with any cache-served stream is discarded whole: its wall clock measured
    /// a lookup. Shared, the round's agents share the archive and reuse is the
    /// measurement. nil = cancelled.
    private func concurrentRung(
        _ rung: BenchmarkSuite, agents: Int, sharedPrefix: Bool, archive: String, tag: String, seq: inout Int,
        model: String, port: UInt16
    ) async throws -> BenchmarkResult? {
        func round() async throws -> [BenchmarkStreamSample] {
            let prompts = (0..<agents).map { i in
                sharedPrefix
                    ? BenchmarkSharedPrefix.prompt(archive: archive, tag: tag, round: seq + 1, agent: i,
                                                   instruction: BenchmarkCorpus.codeInstruction)
                    : BenchmarkCorpus.prompt(archive: archive, tag: tag, seq: seq + 1 + i,
                                             instruction: BenchmarkCorpus.codeInstruction)
            }
            seq += agents
            let api = self.api
            let task = Task {
                try await withThrowingTaskGroup(of: BenchmarkStreamSample.self) { group in
                    for prompt in prompts {
                        group.addTask {
                            try await api.benchmarkStream(port: port, model: model, prompt: prompt, maxTokens: rung.genTokens)
                        }
                    }
                    return try await group.reduce(into: []) { $0.append($1) }
                }
            }
            roundTask = task
            defer { roundTask = nil }
            return try await task.value
        }

        for _ in 0..<rung.warmups {
            if cancelRequested { return nil }
            phase = .warmup(rung: rung.title)
            _ = try? await round()
            progress.completed += 1
        }
        var rounds: [BenchmarkRoundStats] = []
        var promptTokens = 0, completionTokens = 0
        for run in 0..<rung.runs {
            if cancelRequested { return nil }
            phase = .running(rung: rung.title, run: run + 1, of: rung.runs)
            let samples: [BenchmarkStreamSample]
            do { samples = try await round() } catch where cancelRequested { return nil }
            progress.completed += 1
            let reused = !sharedPrefix && samples.contains {
                BenchmarkPrompt.prefillWasReused(promptTokens: $0.promptTokens, cachedTokens: $0.cachedTokens)
            }
            if reused { discardedRuns += 1; continue }
            if let stats = BenchmarkRoundStats.of(samples) {
                rounds.append(stats)
                promptTokens = samples[0].promptTokens
                completionTokens = samples.reduce(0) { $0 + $1.completionTokens } / samples.count
            }
        }
        let m = BenchmarkRoundStats.median(rounds)
        var row = BenchmarkResult(
            sessionId: "", suiteId: rung.id, modelId: model, engineVersion: "",
            prefillTps: 0, decodeTps: m?.medianStreamDecodeTps ?? 0, ttftMs: m?.medianTtftMs ?? 0,
            promptTokens: promptTokens, completionTokens: completionTokens, runs: rounds.count,
            spreadPercent: BenchmarkStats.spreadPercent(rounds.map(\.aggregateDecodeTps)),
            hardware: .unknown, targetTokens: rung.targetTokens)
        row.agents = agents
        row.aggregateDecodeTps = m?.aggregateDecodeTps
        row.aggregatePrefillTps = m?.aggregatePrefillTps
        row.maxTtftMs = m?.maxTtftMs
        if sharedPrefix {
            row.sharedPrefix = true
            row.cachedPromptTokens = m.map { Int($0.medianCachedTokens) }
        }
        return row
    }

    private func request(
        archive: String, tag: String, seq: Int, instruction: String,
        maxTokens: Int, model: String, port: UInt16, returnsContent: Bool = false
    ) async throws -> APIClient.CompletionTimings {
        try await api.benchmarkCompletion(
            port: port,
            model: model,
            prompt: BenchmarkCorpus.prompt(archive: archive, tag: tag, seq: seq, instruction: instruction),
            maxTokens: maxTokens,
            returnsContent: returnsContent
        )
    }
}

extension BenchmarkRunner.Phase {
    /// The status line. Sentences that interpolate format HERE: the view renders
    /// the resolved text verbatim, so a key assembled at the call site can never
    /// match. `failed` carries the server's own words and stays as they came.
    nonisolated var localizedText: String {
        switch self {
        case .idle: return L10n.text("Ready")
        case .calibrating: return L10n.text("Calibrating the token fit")
        case .warmup(let rung): return L10n.format("Warming up — %@", rung)
        case .running(let rung, let run, let total):
            return L10n.format("%@ context — run %lld of %lld", rung, Int64(run), Int64(total))
        case .drift(let run, let total):
            return L10n.format("Drift check — run %lld of %lld", Int64(run), Int64(total))
        case .stopping: return L10n.text("Stopping after the current request…")
        case .cancelled: return L10n.text("Stopped")
        case .done: return L10n.text("Done")
        case .failed(let message): return message
        }
    }
}
