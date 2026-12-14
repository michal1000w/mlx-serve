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

    // MARK: - Formatting

    func testDollarsPickTheirPrecisionBySize() {
        let us = Locale(identifier: "en_US")
        XCTAssertEqual(SavingsFormat.usd(0, locale: us), "$0.00")
        XCTAssertEqual(SavingsFormat.usd(-1, locale: us), "$0.00")
        XCTAssertEqual(SavingsFormat.usd(1234.56, locale: us), "$1,234.56")
        XCTAssertEqual(SavingsFormat.usd(0.01, locale: us), "$0.01")
        XCTAssertEqual(SavingsFormat.usd(12.345678, locale: us), "$12.35")
        XCTAssertEqual(SavingsFormat.usd(0.0042, locale: us), "$0.0042")
        XCTAssertEqual(SavingsFormat.usd(0.0001, locale: us), "$0.0001")
        XCTAssertEqual(SavingsFormat.usd(0.00004, locale: us), "<$0.0001")
    }

    /// The table reuses the usage dashboard's compaction; this pins the sizes a savings row shows.
    func testTokenCountsCompact() {
        XCTAssertEqual(UsageFormat.compact(999), "999")
        XCTAssertEqual(UsageFormat.compact(1_234), "1.2K")
        XCTAssertEqual(UsageFormat.compact(1_250_000), "1.2M")
    }
}
