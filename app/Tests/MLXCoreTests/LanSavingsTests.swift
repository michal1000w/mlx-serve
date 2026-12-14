import XCTest
@testable import MLXCore

final class LanSavingsTests: XCTestCase {
    private func report(_ cost: Double) -> String {
        "{\"version\":1,\"models\":[],\"totals\":{\"requests\":1,\"cost\":\(cost)}}"
    }

    func testEachMacSaysWhatItSavedOrWhyItIsNotSummed() throws {
        let json = """
        {"servers":[{"name":"this","self":true,"report":\(report(1))},
                    {"name":"studio","address":"10.0.0.2:11234","report":\(report(2))},
                    {"name":"mini","address":"10.0.0.3:11234","report":null,"unavailable":"timed out"},
                    {"name":"studio-2","report":\(report(2)),"sameTallyAs":"studio"}],
         "combined":\(report(3)),"unavailable":1}
        """
        let lan = try XCTUnwrap(LanSavings.decode(Data(json.utf8)))
        XCTAssertEqual(lan.combined.totals.cost, 3)
        XCTAssertEqual(lan.macs.map(\.name), ["this", "studio", "mini", "studio-2"])
        XCTAssertTrue(lan.macs[0].isSelf)
        XCTAssertEqual(lan.macs[1].cost, 2)
        XCTAssertEqual(lan.macs[2].status(currency: "USD"), L10n.format("Unavailable: %@", "timed out"))
        XCTAssertEqual(lan.macs[3].status(currency: "USD"), L10n.format("Same tally as %@", "studio"))
        XCTAssertTrue(lan.hasPeers)
    }

    func testAnAnswerWithoutACombinedReportIsRefused() {
        XCTAssertNil(LanSavings.decode(Data("{\"servers\":[]}".utf8)))
        XCTAssertNil(LanSavings.decode(Data("<html>".utf8)))
    }

    func testAFailedLookKeepsTheLastAnswerAndAStoppedServerClearsIt() throws {
        let last = try XCTUnwrap(LanSavings.decode(Data("{\"servers\":[],\"combined\":\(report(1))}".utf8)))
        struct Boom: Error {}
        XCTAssertEqual(LanSavings.after(last, answered: true, fetched: .failure(Boom())), last)
        XCTAssertNil(LanSavings.after(last, answered: false, fetched: .failure(Boom())))
        XCTAssertNil(LanSavings.after(last, answered: true, fetched: .success(nil)))
    }

    func testPeersShowEvenWhenNoMacHasCountedAnything() throws {
        let json = """
        {"servers":[{"name":"this","self":true,"report":{"version":1,"models":[]}},{"name":"mini","report":null,"unavailable":"timed out"}],
         "combined":{"version":1,"models":[]}}
        """
        let lan = try XCTUnwrap(LanSavings.decode(Data(json.utf8)))
        XCTAssertTrue(lan.combined.isEmpty)
        XCTAssertTrue(lan.hasPeers)
    }
}
