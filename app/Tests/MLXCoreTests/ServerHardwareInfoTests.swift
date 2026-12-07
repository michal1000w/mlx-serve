import XCTest
@testable import MLXCore

/// The `/props` "hardware" object: whether the server's MLX reaches the M5 neural accelerators.
final class ServerHardwareInfoTests: XCTestCase {

    private func props(_ accel: Bool, _ status: String) -> [String: Any] {
        ["hardware": ["gpu": "applegpu_g14s", "gpu_gen": 14, "gpu_cores": 38,
                      "neural_accelerators": accel, "status": status] as [String: Any]]
    }

    func testParsesTheHardwareObject() throws {
        let info = try XCTUnwrap(ServerHardwareInfo.parse(props(false, "off (requires M5-class GPU)")))
        XCTAssertEqual(info, ServerHardwareInfo(gpu: "applegpu_g14s", gpuGen: 14, gpuCores: 38,
                                                neuralAccelerators: false, status: "off (requires M5-class GPU)"))
    }

    func testAnOlderServerWithoutTheKeyShowsNothing() {
        XCTAssertNil(ServerHardwareInfo.parse(["memory": [:] as [String: Any]]))
        XCTAssertNil(ServerHardwareInfo.parse(["hardware": ["gpu": "x"]]), "no verdict, no line")
    }

    func testActiveLabel() throws {
        let info = try XCTUnwrap(ServerHardwareInfo.parse(props(true, "on (M5 neural accelerators)")))
        XCTAssertEqual(info.acceleratorLabel, "M5 Neural Accelerators: active")
    }

    func testOffLabelsCarryTheServersReason() throws {
        for (status, reason) in [("off (requires M5-class GPU)", "requires M5-class GPU"),
                                 ("off (requires macOS 26.2+)", "requires macOS 26.2+"),
                                 ("off (turned off on this server: --no-nax or FORCE_GPU_FAMILY_FALLBACK)", "turned off on this server: --no-nax or FORCE_GPU_FAMILY_FALLBACK")] {
            let info = try XCTUnwrap(ServerHardwareInfo.parse(props(false, status)))
            XCTAssertEqual(info.acceleratorLabel, "M5 Neural Accelerators: not available (\(reason))")
        }
    }

    func testAnUnparenthesisedOrEmptyStatusStillReads() {
        let bare = ServerHardwareInfo(gpu: "", gpuGen: 0, gpuCores: 0, neuralAccelerators: false, status: "off")
        XCTAssertEqual(bare.acceleratorLabel, "M5 Neural Accelerators: not available")
        let empty = ServerHardwareInfo(gpu: "", gpuGen: 0, gpuCores: 0, neuralAccelerators: false, status: "")
        XCTAssertEqual(empty.acceleratorLabel, "M5 Neural Accelerators: not available")
    }

    func testNaxAttentionVerdictParsesAndNamesWhy() throws {
        let on = try XCTUnwrap(NaxAttentionInfo.parse(["nax_attention": ["serves": true, "reason": "on"]]))
        XCTAssertTrue(on.serves)
        XCTAssertNotNil(on.note)
        for reason in ["shape", "packed_kv", "disabled"] {
            let off = try XCTUnwrap(NaxAttentionInfo.parse(["nax_attention": ["serves": false, "reason": reason]]))
            XCTAssertNotNil(off.note, reason)
        }
        for reason in ["model", "no_neural_accelerators"] {
            XCTAssertNil(NaxAttentionInfo(serves: false, reason: reason).note, reason)
        }
        XCTAssertNil(NaxAttentionInfo.parse(["memory": [:] as [String: Any]]), "an older server or no loaded model")
    }

    func testQwen4HelpOnlyOnMlxOrFusionWithAccelerators() {
        for type in ["qwen4_exp", "qwen4_exp_text", "qwen4", "qwen4_text", "qwen4_moe", "qwen4_moe_text"] {
            for engine in ["fusion", "mlx", nil] as [String?] {
                XCTAssertNotNil(ServerHardwareInfo.qwen4FastPathHelp(engine: engine, modelType: type, accelerators: true), type)
                XCTAssertNil(ServerHardwareInfo.qwen4FastPathHelp(engine: engine, modelType: type, accelerators: false), type)
            }
        }
        XCTAssertNil(ServerHardwareInfo.qwen4FastPathHelp(engine: "ane", modelType: "qwen4_exp", accelerators: true))
        XCTAssertNil(ServerHardwareInfo.qwen4FastPathHelp(engine: "mlx", modelType: "qwen3_5", accelerators: true))
        XCTAssertNil(ServerHardwareInfo.qwen4FastPathHelp(engine: "mlx", modelType: nil, accelerators: true))
    }

    func testBenchmarkRowsKeepTheLineLocallyAndOldHistoryDecodes() throws {
        var row = BenchmarkResult(sessionId: "s", suiteId: "ctx-v1-4k", modelId: "m", engineVersion: "1",
                                  prefillTps: 900, decodeTps: 40, ttftMs: 200, promptTokens: 4096,
                                  completionTokens: 192, runs: 2, spreadPercent: 1,
                                  hardware: .unknown, targetTokens: 4096, settings: ["kv_quant": "8"])
        let old = try BenchmarkStore.decoder.decode(BenchmarkResult.self, from: BenchmarkStore.encoder.encode(row))
        XCTAssertNil(old.serverHardware)
        XCTAssertNil(BenchmarkSession(id: "s", rungs: [old]).serverHardware)

        row.serverHardware = ServerHardwareInfo.parse(props(true, "on (M5 neural accelerators)"))
        let back = try BenchmarkStore.decoder.decode(BenchmarkResult.self, from: BenchmarkStore.encoder.encode(row))
        XCTAssertEqual(BenchmarkSession(id: "s", rungs: [back]).serverHardware?.neuralAccelerators, true)

        let shared = try BenchmarkStore.encoder.encode(row.communityRow)
        let keys = try XCTUnwrap(JSONSerialization.jsonObject(with: shared) as? [String: Any]).keys
        XCTAssertFalse(keys.contains("serverHardware"), "the board's rules refuse unknown keys")
    }
}
