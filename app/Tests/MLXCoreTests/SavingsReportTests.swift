import XCTest
@testable import MLXCore

/// The Savings section reads the server's `/v1/usage` body, or `~/.mlx-serve/usage.json` (the same bytes).
final class SavingsReportTests: XCTestCase {

    private static let fixture = """
    {
      "version": 1,
      "since": "2026-12-14T09:30:00Z",
      "updated": "2026-12-14T10:00:00Z",
      "currency": "USD",
      "unit": "per 1M tokens",
      "checked": "2026-12-01",
      "models": [
        {"model": "mlx-community/Qwen4-35B-A3B-4bit", "label": "Qwen4-35B-A3B", "priced": true, "basis": "official",
         "provider": "Alibaba Cloud Model Studio", "apiModel": "qwen4-35b-a3b", "source": "https://example.com/pricing",
         "note": "tiered", "requests": 12, "promptTokens": 1000, "cachedTokens": 500, "completionTokens": 300, "cost": 0.0123},
        {"model": "some-local-only-model", "label": null, "priced": false, "basis": null, "provider": null, "apiModel": null,
         "source": null, "note": null, "requests": 3, "promptTokens": 10, "cachedTokens": 0, "completionTokens": 5, "cost": 0}
      ],
      "totals": {"requests": 15, "promptTokens": 1010, "cachedTokens": 500, "completionTokens": 305, "cost": 0.0123,
                 "unpricedRequests": 3}
    }
    """

    private func decode(_ json: String) -> SavingsReport? { SavingsReport.decode(Data(json.utf8)) }

    // MARK: - Decoder

    func testDecodesTheFullBody() throws {
        let report = try XCTUnwrap(decode(Self.fixture))
        XCTAssertEqual(report.since, ISO8601DateFormatter().date(from: "2026-12-14T09:30:00Z"))
        XCTAssertEqual(report.updated, ISO8601DateFormatter().date(from: "2026-12-14T10:00:00Z"))
        let checked = try XCTUnwrap(report.checked)
        XCTAssertEqual(Calendar.current.dateComponents([.year, .month, .day], from: checked),
                       DateComponents(year: 2026, month: 12, day: 1))
        XCTAssertEqual(report.models.count, 2)

        let priced = report.models[0]
        XCTAssertEqual(priced.model, "mlx-community/Qwen4-35B-A3B-4bit")
        XCTAssertEqual(priced.label, "Qwen4-35B-A3B")
        XCTAssertTrue(priced.priced)
        XCTAssertFalse(priced.isNearest)
        XCTAssertEqual(priced.provider, "Alibaba Cloud Model Studio")
        XCTAssertEqual(priced.apiModel, "qwen4-35b-a3b")
        XCTAssertEqual(priced.source, URL(string: "https://example.com/pricing"))
        XCTAssertEqual(priced.note, "tiered")
        XCTAssertEqual([priced.requests, priced.promptTokens, priced.cachedTokens, priced.completionTokens], [12, 1000, 500, 300])
        XCTAssertEqual(priced.cost, 0.0123, accuracy: 1e-12)

        XCTAssertEqual(report.totals, SavingsReport.Totals(requests: 15, promptTokens: 1010, cachedTokens: 500,
                                                           completionTokens: 305, cost: 0.0123, unpricedRequests: 3))
    }

    func testAnUnpricedRowHasNoPriceFacts() throws {
        let row = try XCTUnwrap(decode(Self.fixture)?.models[1])
        XCTAssertFalse(row.priced)
        XCTAssertNil(row.label)
        XCTAssertNil(row.basis)
        XCTAssertNil(row.provider)
        XCTAssertNil(row.source)
        XCTAssertEqual(row.cost, 0)
        XCTAssertEqual(row.requests, 3)
    }

    func testNearestBasisIsFlagged() throws {
        let json = #"{"version":1,"models":[{"model":"m","priced":true,"basis":"nearest","cost":1}]}"#
        XCTAssertTrue(try XCTUnwrap(decode(json)?.models.first).isNearest)
    }

    func testMissingFieldsAreNilOrZeroAndExtraFieldsAreIgnored() throws {
        let json = """
        {"version": 1, "future": {"x": [1, 2]}, "since": null,
         "models": [{"model": "m", "requests": "twelve", "brandNew": true}]}
        """
        let report = try XCTUnwrap(decode(json))
        XCTAssertNil(report.since)
        XCTAssertNil(report.updated)
        XCTAssertNil(report.checked)
        XCTAssertEqual(report.totals, SavingsReport.Totals())
        let row = try XCTUnwrap(report.models.first)
        XCTAssertFalse(row.priced)
        XCTAssertEqual([row.requests, row.promptTokens, row.cachedTokens, row.completionTokens], [0, 0, 0, 0])
        XCTAssertEqual(row.cost, 0)
    }

    func testNegativeNumbersReadAsZero() throws {
        let json = """
        {"version": 1, "models": [{"model": "m", "requests": -3, "promptTokens": -1, "cachedTokens": -2,
                                   "completionTokens": -4, "cost": -0.5}],
         "totals": {"requests": -1, "promptTokens": -1, "cachedTokens": -1, "completionTokens": -1, "cost": -2,
                    "unpricedRequests": -7}}
        """
        let report = try XCTUnwrap(decode(json))
        let row = try XCTUnwrap(report.models.first)
        XCTAssertEqual([row.requests, row.promptTokens, row.cachedTokens, row.completionTokens], [0, 0, 0, 0])
        XCTAssertEqual(row.cost, 0)
        XCTAssertEqual(report.totals, SavingsReport.Totals())
    }

    func testARowWithoutAModelIdIsDropped() throws {
        let report = try XCTUnwrap(decode(#"{"version":1,"models":[{"requests":3},{"model":"m"}]}"#))
        XCTAssertEqual(report.models.map(\.model), ["m"])
    }

    func testANewerVersionIsRefused() {
        XCTAssertNil(decode(Self.fixture.replacingOccurrences(of: "\"version\": 1", with: "\"version\": 2")))
    }

    func testGarbageIsRefused() {
        XCTAssertNil(decode("not json"))
        XCTAssertNil(decode("[1, 2, 3]"))
        XCTAssertNil(decode("{}"))
        XCTAssertNil(decode(""))
    }

    func testAResetBodyIsEmpty() throws {
        let report = try XCTUnwrap(decode(#"{"version":1,"since":null,"models":[],"totals":{"requests":0,"cost":0}}"#))
        XCTAssertTrue(report.isEmpty)
        XCTAssertFalse(try XCTUnwrap(decode(Self.fixture)).isEmpty)
    }

    // MARK: - File reader

    private func tempFile() -> URL {
        FileManager.default.temporaryDirectory.appendingPathComponent("usage-\(UUID().uuidString).json")
    }

    func testAMissingFileReadsAsNothingRecorded() {
        XCTAssertEqual(SavingsReport.read(contentsOf: tempFile()), .missing)
    }

    func testACorruptFileReadsAsUnreadable() throws {
        let url = tempFile()
        defer { try? FileManager.default.removeItem(at: url) }
        try Data("{\"version\": 1, \"models\": [".utf8).write(to: url)
        XCTAssertEqual(SavingsReport.read(contentsOf: url), .unreadable)
    }

    func testAWrittenSnapshotReadsBack() throws {
        let url = tempFile()
        defer { try? FileManager.default.removeItem(at: url) }
        try Data(Self.fixture.utf8).write(to: url)
        XCTAssertEqual(SavingsReport.read(contentsOf: url), .report(try XCTUnwrap(decode(Self.fixture))))
    }

    func testTheSnapshotLivesBesideTheServersOtherState() {
        XCTAssertEqual(SavingsReport.defaultFile.path,
                       NSString(string: "~/.mlx-serve/usage.json").expandingTildeInPath)
    }

    // MARK: - Reset

    func testOnlyATallyWithRowsCanBeReset() throws {
        XCTAssertFalse(SavingsReport.Reading.missing.canReset)
        XCTAssertFalse(SavingsReport.Reading.unreadable.canReset)
        XCTAssertFalse(SavingsReport.Reading.report(SavingsReport()).canReset)
        XCTAssertTrue(SavingsReport.Reading.report(try XCTUnwrap(decode(Self.fixture))).canReset)
    }

    private func tempDir() throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("savings-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    func testResetMovesTheTallyAsideUnderItsResetName() throws {
        let dir = try tempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let url = dir.appendingPathComponent("usage.json")
        try Data(Self.fixture.utf8).write(to: url)
        try SavingsReport.resetFile(at: url, now: Date(timeIntervalSince1970: 1_800_000_000))
        XCTAssertFalse(FileManager.default.fileExists(atPath: url.path))
        let kept = dir.appendingPathComponent("usage.json.reset-1800000000")
        XCTAssertEqual(try Data(contentsOf: kept), Data(Self.fixture.utf8))
        XCTAssertTrue(FileManager.default.fileExists(atPath: dir.appendingPathComponent("usage.json.lock").path))
    }

    func testResettingWithNoTallyIsNotAnError() throws {
        let dir = try tempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        XCTAssertNoThrow(try SavingsReport.resetFile(at: dir.appendingPathComponent("usage.json"), now: Date()))
        XCTAssertNoThrow(try SavingsReport.resetFile(at: dir.appendingPathComponent("absent/usage.json"), now: Date()))
    }

    /// The server writes under an exclusive flock on `usage.json.lock`; a reset must wait for it.
    func testResetWaitsForTheServersLock() throws {
        let dir = try tempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let url = dir.appendingPathComponent("usage.json")
        try Data(Self.fixture.utf8).write(to: url)
        let fd = open(dir.appendingPathComponent("usage.json.lock").path, O_RDWR | O_CREAT, 0o644)
        XCTAssertGreaterThanOrEqual(fd, 0)
        XCTAssertEqual(flock(fd, LOCK_EX), 0)
        let done = expectation(description: "reset")
        DispatchQueue.global().async {
            try? SavingsReport.resetFile(at: url, now: Date(timeIntervalSince1970: 1))
            done.fulfill()
        }
        Thread.sleep(forTimeInterval: 0.3)
        XCTAssertTrue(FileManager.default.fileExists(atPath: url.path), "reset ran while the lock was held")
        flock(fd, LOCK_UN)
        close(fd)
        wait(for: [done], timeout: 5)
        XCTAssertFalse(FileManager.default.fileExists(atPath: url.path))
    }

    // MARK: - Status line

    func testWhereTheNumbersComeFrom() {
        XCTAssertEqual(SavingsReport.Source(running: true, answered: true), .live)
        XCTAssertEqual(SavingsReport.Source(running: false, answered: false), .serverStopped)
        XCTAssertEqual(SavingsReport.Source(running: true, answered: false), .serverNotAnswering)
    }

    func testTheRowTooltipCarriesThePricesAPINoteAndSource() throws {
        let r = try XCTUnwrap(decode(Self.fixture)).models[0]
        XCTAssertTrue(r.priced)
        for part in [r.model, r.apiModel, r.note, r.source?.absoluteString].compactMap({ $0 }) {
            XCTAssertTrue(r.priceDetail.contains(part), part)
        }
    }

    func testACountOfOneIsOneNotABoolean() throws {
        // JSONSerialization hands 1 and 0 back as NSNumbers that also cast to Bool; only true/false are refused.
        let one = try XCTUnwrap(decode(Self.fixture.replacingOccurrences(of: "\"requests\": 12", with: "\"requests\": 1")))
        XCTAssertEqual(one.models[0].requests, 1)
        let flag = try XCTUnwrap(decode(Self.fixture.replacingOccurrences(of: "\"requests\": 12", with: "\"requests\": true")))
        XCTAssertEqual(flag.models[0].requests, 0)
    }

    func testALiveAnswerComparesWithoutItsAnswerTime() throws {
        // The server stamps `updated` on every answer; only the counts may redraw the form.
        let first = try XCTUnwrap(decode(Self.fixture))
        let later = try XCTUnwrap(decode(Self.fixture.replacingOccurrences(of: "2026-12-14T10:00:00Z", with: "2026-12-14T10:00:05Z")))
        XCTAssertNotEqual(first, later)
        XCTAssertEqual(SavingsReport.live(first), SavingsReport.live(later))
        XCTAssertNil(SavingsReport.live(first).updated)
    }

    func testTheStatusLineNamesTheSource() {
        let saved = Date(timeIntervalSince1970: 1_800_000_000)
        let at = SavingsFormat.dateTime(saved)
        XCTAssertEqual(SavingsReport.statusLine(.live, updated: saved), "Live from the running server")
        XCTAssertEqual(SavingsReport.statusLine(.serverStopped, updated: saved), "Server stopped · last saved \(at)")
        XCTAssertNil(SavingsReport.statusLine(.serverStopped, updated: nil))
        XCTAssertEqual(SavingsReport.statusLine(.serverNotAnswering, updated: saved),
                       "Saved tally; the server did not answer · last saved \(at)")
        XCTAssertEqual(SavingsReport.statusLine(.serverNotAnswering, updated: nil),
                       "Saved tally; the server did not answer")
    }

    func testTheResetWarningMatchesWhatTheResetDoes() {
        // A running server overwrites its tally; a stopped one's file is renamed aside, so it can be recovered.
        XCTAssertTrue(SavingsReport.resetWarning(serverRunning: true).contains("cannot be undone"))
        let stopped = SavingsReport.resetWarning(serverRunning: false)
        XCTAssertFalse(stopped.contains("cannot be undone"))
        XCTAssertTrue(stopped.contains("usage.json.reset-"))
    }

    // MARK: - Price source links

    func testOnlyWebSourcesAreLinked() {
        XCTAssertEqual(SavingsFormat.linkableSource("http://example.com/p"), URL(string: "http://example.com/p"))
        XCTAssertEqual(SavingsFormat.linkableSource("https://example.com/p"), URL(string: "https://example.com/p"))
        XCTAssertEqual(SavingsFormat.linkableSource("HTTPS://example.com/p"), URL(string: "HTTPS://example.com/p"))
        for bad in ["javascript:alert(1)", "file:///etc/passwd", "ftp://example.com/x", "", "not a url", "//example.com"] {
            XCTAssertNil(SavingsFormat.linkableSource(bad), bad)
        }
        XCTAssertNil(SavingsFormat.linkableSource(nil))
    }

    func testADecodedRowDropsANonWebSource() throws {
        let json = #"{"version":1,"models":[{"model":"m","priced":true,"source":"javascript:alert(1)"}]}"#
        XCTAssertNil(try XCTUnwrap(decode(json)?.models.first).source)
    }

    // MARK: - Formatting

    func testDollarsPickTheirPrecisionBySize() {
        let us = Locale(identifier: "en_US")
        func usd(_ x: Double) -> String { SavingsFormat.money(x, currency: "USD", locale: us) }
        XCTAssertEqual(usd(0), "$0.00")
        XCTAssertEqual(usd(-1), "$0.00")
        XCTAssertEqual(usd(1234.56), "$1,234.56")
        XCTAssertEqual(usd(0.01), "$0.01")
        XCTAssertEqual(usd(12.345678), "$12.35")
        XCTAssertEqual(usd(0.0042), "$0.0042")
        XCTAssertEqual(usd(0.0001), "$0.0001")
        XCTAssertEqual(usd(0.00004), "<$0.0001")
    }

    func testMoneyIsPrintedInTheBodysCurrency() {
        let us = Locale(identifier: "en_US")
        XCTAssertEqual(SavingsFormat.money(1234.56, currency: "EUR", locale: us), "€1,234.56")
        XCTAssertEqual(SavingsFormat.money(0.0042, currency: "EUR", locale: us), "€0.0042")
    }

    func testTheCurrencyIsReadFromTheBody() throws {
        XCTAssertEqual(try XCTUnwrap(decode(Self.fixture)).currency, "USD")
        let eur = Self.fixture.replacingOccurrences(of: "\"currency\": \"USD\"", with: "\"currency\": \"EUR\"")
        XCTAssertEqual(try XCTUnwrap(decode(eur)).currency, "EUR")
        XCTAssertEqual(try XCTUnwrap(decode(#"{"version":1}"#)).currency, "USD")
        for bad in [#""eur""#, #""EURO""#, #""E1R""#, #""""#, "1", "null", #""US$""#, #""ÉUR""#] {
            XCTAssertEqual(try XCTUnwrap(decode(#"{"version":1,"currency":\#(bad)}"#)).currency, "USD", bad)
        }
    }

    // MARK: - Accessibility

    func testARowReadsAsOneSentenceWithExactCounts() throws {
        let us = Locale(identifier: "en_US")
        var row = try XCTUnwrap(decode(Self.fixture)?.models[0])
        row.requests = 12_345
        row.cost = 0.0042
        XCTAssertEqual(SavingsReport.accessibilityLabel(row, currency: "USD", locale: us),
                       "Qwen4-35B-A3B, Official price, 12,345 requests, 1,000 prompt tokens, 500 cached tokens, 300 generated tokens, $0.0042")
        XCTAssertEqual(SavingsReport.accessibilityLabel(row, currency: "EUR", locale: us),
                       "Qwen4-35B-A3B, Official price, 12,345 requests, 1,000 prompt tokens, 500 cached tokens, 300 generated tokens, €0.0042")
        row.label = nil
        XCTAssertTrue(SavingsReport.accessibilityLabel(row, currency: "USD", locale: us)
            .hasPrefix(ModelDisplayName.pretty(row.model) + ", "))
    }

    func testTheLabelSaysOnWhatBasisTheRowWasCosted() throws {
        let report = try XCTUnwrap(decode(Self.fixture))
        var nearest = report.models[0]
        nearest.basis = "nearest"
        XCTAssertTrue(SavingsReport.accessibilityLabel(nearest, currency: "USD").contains(", Nearest comparable, "))
        XCTAssertTrue(SavingsReport.accessibilityLabel(report.models[1], currency: "USD").contains(", No official API price, "))
    }

    /// The table reuses the usage dashboard's compaction; this pins the sizes a savings row shows.
    func testTokenCountsCompact() {
        XCTAssertEqual(UsageFormat.compact(999), "999")
        XCTAssertEqual(UsageFormat.compact(1_234), "1.2K")
        XCTAssertEqual(UsageFormat.compact(1_250_000), "1.2M")
    }
}
