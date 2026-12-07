import XCTest
@testable import MLXCore

/// Bar: the startup model restarts the server (a hot reload re-bills it under
/// `--max-resident-mem` and 503s); other resident models hot-reload; nothing
/// resident = save only.
final class ModelSettingsApplyTests: XCTestCase {
    func testStartupModelRestarts() {
        XCTAssertEqual(ModelSettingsApply.plan(serverRunning: true, loaded: true, isStartupModel: true), .restart)
    }
    func testOtherResidentModelReloads() {
        XCTAssertEqual(ModelSettingsApply.plan(serverRunning: true, loaded: true, isStartupModel: false), .reload)
    }
    func testNotResidentSavesOnly() {
        XCTAssertEqual(ModelSettingsApply.plan(serverRunning: true, loaded: false, isStartupModel: true), .saveOnly)
        XCTAssertEqual(ModelSettingsApply.plan(serverRunning: false, loaded: true, isStartupModel: true), .saveOnly)
    }
}

final class ModelSettingsMtpRowsTests: XCTestCase {
    func testNoHeadHidesBoth() {
        let r = ModelSettingsApply.mtpRows(available: false, mtp: true)
        XCTAssertFalse(r.mtp); XCTAssertFalse(r.acceptance)
    }
    func testHeadShowsAcceptanceUnlessOff() {
        XCTAssertTrue(ModelSettingsApply.mtpRows(available: true, mtp: nil).acceptance)
        XCTAssertFalse(ModelSettingsApply.mtpRows(available: true, mtp: false).acceptance)
    }
    func testOlderServerShowsBoth() {
        let r = ModelSettingsApply.mtpRows(available: nil, mtp: nil)
        XCTAssertTrue(r.mtp); XCTAssertTrue(r.acceptance)
    }
    /// The server forces exact MTP acceptance while a DFlash drafter is bound.
    func testADflashSocketHidesAcceptance() {
        XCTAssertFalse(ModelSettingsApply.mtpRows(available: true, mtp: nil, dflash: true).acceptance)
        let dflash2 = DrafterGem(kind: .dflash2, repo: "z-lab/x", subfolder: nil, sizeGB: 1)
        let mtp = DrafterGem(kind: .mtp, repo: "", subfolder: nil, sizeGB: 0)
        XCTAssertTrue(DrafterSocket.gem(dflash2).bindsDflash(localDrafter: false))
        XCTAssertFalse(DrafterSocket.gem(mtp).bindsDflash(localDrafter: true))
        XCTAssertTrue(DrafterSocket.automatic.bindsDflash(localDrafter: true), "auto loads the pack's drafter/")
        XCTAssertFalse(DrafterSocket.automatic.bindsDflash(localDrafter: false))
        XCTAssertFalse(DrafterSocket.empty.bindsDflash(localDrafter: true))
    }
}

/// The engine picker offers what the server's row lists (`engines`), never a list of its own.
final class ModelSettingsEngineRowTests: XCTestCase {
    func testThePickerOffersAutomaticAndTheRowsEngines() {
        XCTAssertEqual(ModelSettingsApply.engineChoices(engines: ["mlx", "ane"], stored: nil), ["", "mlx", "ane"])
        XCTAssertEqual(ModelSettingsApply.engineChoices(engines: ["mlx"], stored: nil), [], "one engine is no choice")
        XCTAssertEqual(ModelSettingsApply.engineChoices(engines: [], stored: nil), [], "an older server lists none")
        XCTAssertEqual(ModelSettingsApply.engineChoices(engines: ["mlx"], stored: "ane"), ["", "mlx", "ane"],
                       "a stored choice the server no longer lists stays visible, so it can be reset")
    }

    func testFusionIsServerWideSoThePickerLeavesItOutUnlessStored() {
        XCTAssertEqual(ModelSettingsApply.engineChoices(engines: ["mlx", "fusion"], stored: nil), [])
        XCTAssertEqual(ModelSettingsApply.engineChoices(engines: ["mlx", "ane", "fusion"], stored: nil), ["", "mlx", "ane"])
        XCTAssertEqual(ModelSettingsApply.engineChoices(engines: ["mlx", "fusion"], stored: "fusion"), ["", "mlx", "fusion"],
                       "an older per-model Fusion choice stays visible, so it can be reset")
        XCTAssertEqual(ModelSettingsApply.engineLabel("fusion"), "Fusion (experimental)")
    }

    func testFusionInfoNamesSupportAndUse() {
        let q4 = ["mlx", "fusion"]
        XCTAssertNil(ModelSettingsApply.fusionInfo(engines: ["mlx"], servedEngine: nil, storedEngine: nil, fusionOn: true))
        XCTAssertEqual(ModelSettingsApply.fusionInfo(engines: q4, servedEngine: "fusion", storedEngine: nil, fusionOn: true),
                       "Fusion: in use for this model.")
        XCTAssertEqual(ModelSettingsApply.fusionInfo(engines: q4, servedEngine: nil, storedEngine: nil, fusionOn: false),
                       "Fusion: supported. Turn it on in Settings › Engines.")
        XCTAssertEqual(ModelSettingsApply.fusionInfo(engines: q4, servedEngine: "mlx", storedEngine: nil, fusionOn: true),
                       "Fusion: supported and switched on; it applies once the server restarts with it and this model loads.")
        XCTAssertEqual(ModelSettingsApply.fusionInfo(engines: q4, servedEngine: nil, storedEngine: "fusion", fusionOn: false),
                       "Fusion: chosen for this model; it applies the next time this model loads.")
        XCTAssertEqual(ModelSettingsApply.fusionInfo(engines: q4, servedEngine: "mlx", storedEngine: "mlx", fusionOn: true),
                       "Fusion: supported, but this model's engine is set to MLX (GPU).")
    }

    func testTheRowOfAModelIsTheOneItsPathEndsIn() {
        let rows = [ModelInfo(name: "org/a", quantBits: 4, layers: 1, hiddenSize: 1, vocabSize: 1,
                              contextLength: 1, modelMaxTokens: 1, engines: ["mlx", "ane"])]
        XCTAssertEqual(ModelSettingsApply.row(for: "/models/org/a", in: rows)?.engines, ["mlx", "ane"])
        XCTAssertNil(ModelSettingsApply.row(for: "/models/org/b", in: rows))
    }
}

/// Mirrors the server's `mtp.dirAdvertisesMtp`: sidecar file, index marker, or qwen4's own head.
final class LocalMtpHeadProbeTests: XCTestCase {
    private func dir(_ name: String) throws -> String {
        let d = NSTemporaryDirectory() + "mtp-probe-\(UUID().uuidString)/\(name)"
        try FileManager.default.createDirectory(atPath: d, withIntermediateDirectories: true)
        return d
    }
    func testNoHead() throws {
        let d = try dir("plain")
        try "{}".write(toFile: d + "/config.json", atomically: true, encoding: .utf8)
        try #"{"weight_map":{"model.layers.0.mlp.up_proj.weight":"a.safetensors"}}"#
            .write(toFile: d + "/model.safetensors.index.json", atomically: true, encoding: .utf8)
        XCTAssertFalse(DownloadManager.dirHasMtpHead(atDir: d))
    }
    func testSidecarFile() throws {
        let d = try dir("sidecar")
        try FileManager.default.createDirectory(atPath: d + "/mtp", withIntermediateDirectories: true)
        try Data([1]).write(to: URL(fileURLWithPath: d + "/mtp/weights.safetensors"))
        XCTAssertTrue(DownloadManager.dirHasMtpHead(atDir: d))
    }
    func testIndexMarkers() throws {
        for key in ["language_model.mtp.fc.weight", "mtp.eh_proj.weight", "language_model.mtp.fc_hidden.weight", "mtp.fc_hidden.weight"] {
            let d = try dir("idx")
            try #"{"weight_map":{"\#(key)":"a.safetensors"}}"#
                .write(toFile: d + "/model.safetensors.index.json", atomically: true, encoding: .utf8)
            XCTAssertTrue(DownloadManager.dirHasMtpHead(atDir: d), key)
        }
    }
}
