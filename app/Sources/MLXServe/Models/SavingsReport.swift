import Foundation

/// What local inference saved against the official paid APIs: the server's `GET /v1/usage` body, which it also
/// writes to `~/.mlx-serve/usage.json`. The server prices every request (tiers depend on each one), so the app
/// only displays `cost`, never recomputes it.
struct SavingsReport: Equatable {
    static let supportedVersion = 1
    static let defaultFile = URL(fileURLWithPath: NSString(string: "~/.mlx-serve/usage.json").expandingTildeInPath)

    var since: Date?
    var updated: Date?
    /// The price book's date.
    var checked: Date?
    /// ISO 4217 code every `cost` is in.
    var currency = "USD"
    var models: [Row] = []
    var totals = Totals()

    struct Row: Equatable, Identifiable {
        var model: String
        var label: String?
        var priced = false
        /// "official" (the model's own API price) or "nearest" (a comparable model's price).
        var basis: String?
        var provider: String?
        var apiModel: String?
        var source: URL?
        var note: String?

        /// The model id, then the price's API, note and source: the row name's tooltip. No rates: `/v1/usage` rows carry none.
        var priceDetail: String {
            guard priced else { return model }
            let api = [provider, apiModel].compactMap { $0 }.joined(separator: " · ")
            return [model, api, note ?? "", source?.absoluteString ?? ""].filter { !$0.isEmpty }.joined(separator: "\n")
        }
        /// `promptTokens` excludes `cachedTokens`; `completionTokens` includes reasoning.
        var requests: Int64 = 0
        var promptTokens: Int64 = 0
        var cachedTokens: Int64 = 0
        var completionTokens: Int64 = 0
        var cost: Double = 0

        var id: String { model }
        var displayName: String { label ?? ModelDisplayName.pretty(model) }
        var isNearest: Bool { basis == "nearest" }
    }

    struct Totals: Equatable {
        var requests: Int64 = 0
        var promptTokens: Int64 = 0
        var cachedTokens: Int64 = 0
        var completionTokens: Int64 = 0
        var cost: Double = 0
        var unpricedRequests: Int64 = 0
    }

    var isEmpty: Bool { models.isEmpty }

    /// A live answer without its answer time: the server stamps `updated` on every answer, so it would redraw the form
    /// on every poll. Only a saved file's `updated` means something ("last saved").
    static func live(_ report: SavingsReport) -> SavingsReport {
        var r = report
        r.updated = nil
        return r
    }

    /// nil for anything but a version-1 object; past that, a field that is missing or mistyped reads as nil or 0.
    static func decode(_ data: Data) -> SavingsReport? {
        guard let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              number(json["version"])?.intValue == supportedVersion else { return nil }
        var report = SavingsReport()
        report.since = (json["since"] as? String).flatMap(instant)
        report.updated = (json["updated"] as? String).flatMap(instant)
        report.checked = (json["checked"] as? String).flatMap(day)
        if let code = json["currency"] as? String, code.count == 3,
           code.unicodeScalars.allSatisfy({ ("A"..."Z").contains($0) }) {
            report.currency = code
        }
        report.models = (json["models"] as? [[String: Any]] ?? []).compactMap(row)
        if let t = json["totals"] as? [String: Any] {
            report.totals = Totals(requests: count(t["requests"]), promptTokens: count(t["promptTokens"]),
                                   cachedTokens: count(t["cachedTokens"]), completionTokens: count(t["completionTokens"]),
                                   cost: amount(t["cost"]), unpricedRequests: count(t["unpricedRequests"]))
        }
        return report
    }

    /// One row read as a sentence, with exact counts where the cells abbreviate.
    static func accessibilityLabel(_ row: Row, currency: String, locale: Locale = .current) -> String {
        func n(_ v: Int64) -> String { v.formatted(.number.locale(locale)) }
        return L10n.format("%1$@, %2$@, %3$@ requests, %4$@ prompt tokens, %5$@ cached tokens, %6$@ generated tokens, %7$@",
                           row.displayName, basis(row), n(row.requests), n(row.promptTokens), n(row.cachedTokens),
                           n(row.completionTokens), SavingsFormat.money(row.cost, currency: currency, locale: locale))
    }

    /// On what basis a row was costed, as its badge reads.
    static func basis(_ row: Row) -> String {
        !row.priced ? L10n.text("No official API price")
            : row.isNearest ? L10n.text("Nearest comparable") : L10n.text("Official price")
    }

    enum Reading: Equatable {
        case missing
        /// Corrupt, or written by a newer server.
        case unreadable
        case report(SavingsReport)

        /// An unreadable file is left for the server to judge: a newer server's tally is not ours to clear.
        var canReset: Bool {
            if case .report(let r) = self { return !r.isEmpty }
            return false
        }
    }

    /// Where the shown numbers come from.
    enum Source: Equatable {
        case live
        case serverStopped
        /// The server runs but `/v1/usage` failed, so the numbers are its last saved file.
        case serverNotAnswering

        init(running: Bool, answered: Bool) {
            self = answered ? .live : running ? .serverNotAnswering : .serverStopped
        }
    }

    static func statusLine(_ source: Source, updated: Date?) -> String? {
        switch source {
        case .live:
            return L10n.text("Live from the running server")
        case .serverStopped:
            return updated.map { L10n.format("Server stopped · last saved %@", SavingsFormat.dateTime($0)) }
        case .serverNotAnswering:
            return updated.map { L10n.format("Saved tally; the server did not answer · last saved %@", SavingsFormat.dateTime($0)) }
                ?? L10n.text("Saved tally; the server did not answer")
        }
    }

    /// What Reset does: a running server overwrites its tally, a stopped one's file is renamed aside by `resetFile`.
    static func resetWarning(serverRunning: Bool) -> String {
        serverRunning
            ? L10n.text("This clears lifetime token and cost counters for all models. This cannot be undone.")
            : L10n.text("This clears lifetime token and cost counters for all models. The old tally is kept in ~/.mlx-serve as usage.json.reset-<time>.")
    }

    /// Resets a stopped server's tally: under the server's own exclusive flock on `<file>.lock`, renames the file to
    /// `<file>.reset-<unix seconds>` so it can be recovered. The server starts a fresh tally when it finds none.
    static func resetFile(at url: URL, now: Date) throws {
        let fd = open(url.path + ".lock", O_RDWR | O_CREAT | O_CLOEXEC, 0o644)
        if fd < 0 {
            if errno == ENOENT { return }  // no directory, so no tally
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
        defer { close(fd) }
        while flock(fd, LOCK_EX) != 0 {
            guard errno == EINTR else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
        }
        defer { flock(fd, LOCK_UN) }
        let kept = url.path + ".reset-\(Int64(now.timeIntervalSince1970))"
        if rename(url.path, kept) != 0, errno != ENOENT {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
    }

    static func read(contentsOf url: URL = defaultFile) -> Reading {
        guard let data = try? Data(contentsOf: url) else {
            return FileManager.default.fileExists(atPath: url.path) ? .unreadable : .missing
        }
        return decode(data).map(Reading.report) ?? .unreadable
    }

    private static func row(_ j: [String: Any]) -> Row? {
        guard let model = j["model"] as? String, !model.isEmpty else { return nil }
        return Row(model: model, label: j["label"] as? String, priced: j["priced"] as? Bool ?? false,
                   basis: j["basis"] as? String, provider: j["provider"] as? String,
                   apiModel: j["apiModel"] as? String, source: SavingsFormat.linkableSource(j["source"] as? String),
                   note: j["note"] as? String, requests: count(j["requests"]), promptTokens: count(j["promptTokens"]),
                   cachedTokens: count(j["cachedTokens"]), completionTokens: count(j["completionTokens"]),
                   cost: amount(j["cost"]))
    }

    /// A JSON number; `v is Bool` would also refuse 0 and 1, which JSONSerialization bridges to Bool.
    private static func number(_ v: Any?) -> NSNumber? {
        guard let n = v as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID() else { return nil }
        return n
    }

    private static func count(_ v: Any?) -> Int64 {
        guard let n = number(v) else { return 0 }
        return max(0, n.int64Value)
    }

    private static func amount(_ v: Any?) -> Double {
        guard let n = number(v), n.doubleValue.isFinite else { return 0 }
        return max(0, n.doubleValue)
    }

    private static func instant(_ s: String) -> Date? {
        let f = ISO8601DateFormatter()
        if let d = f.date(from: s) { return d }
        f.formatOptions.insert(.withFractionalSeconds)
        return f.date(from: s)
    }

    /// A calendar day, read in the local zone so it prints as the same day it names.
    private static func day(_ s: String) -> Date? {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.dateFormat = "yyyy-MM-dd"
        return f.date(from: s)
    }
}

enum SavingsFormat {
    /// Cents once there are any; four decimals below a cent, so a few cheap requests are not shown as nothing.
    static func money(_ x: Double, currency: String, locale: Locale = .current) -> String {
        func style(_ digits: Int) -> FloatingPointFormatStyle<Double>.Currency {
            .currency(code: currency).precision(.fractionLength(digits)).locale(locale)
        }
        guard x > 0, x.isFinite else { return 0.0.formatted(style(2)) }
        if x >= 0.01 { return x.formatted(style(2)) }
        if x < 0.0001 { return "<" + 0.0001.formatted(style(4)) }
        return x.formatted(style(4))
    }

    /// Only a web page is linked: a price book entry is data, and a `file:` or `javascript:` link is not one to open.
    static func linkableSource(_ s: String?) -> URL? {
        guard let s, let url = URL(string: s), let scheme = url.scheme?.lowercased(),
              scheme == "http" || scheme == "https", url.host?.isEmpty == false else { return nil }
        return url
    }

    static func date(_ d: Date) -> String { d.formatted(date: .abbreviated, time: .omitted) }
    static func dateTime(_ d: Date) -> String { d.formatted(date: .abbreviated, time: .shortened) }
}

/// The server's `GET /v1/usage/lan`: every Mac's savings on this network, summed, and a line per Mac.
struct LanSavings: Equatable {
    var combined: SavingsReport
    var macs: [Mac] = []

    struct Mac: Equatable, Identifiable {
        var name: String
        var isSelf = false
        /// What it saved; nil when it did not answer or repeats another's tally.
        var cost: Double?
        var unavailable: String?
        var sameTallyAs: String?

        var id: String { name }

        func status(currency: String, locale: Locale = .current) -> String {
            if let same = sameTallyAs { return L10n.format("Same tally as %@", same) }
            if let cost { return SavingsFormat.money(cost, currency: currency, locale: locale) }
            return L10n.format("Unavailable: %@", unavailable ?? "")
        }
    }

    /// True when another Mac answered or was found: alone, the section says nothing the table does not.
    var hasPeers: Bool { macs.contains { !$0.isSelf } }

    /// What to show after a look: nothing once this server stops answering, the last answer when only the LAN
    /// call failed (a peer's slowness should not blank the section).
    static func after(_ last: LanSavings?, answered: Bool, fetched: Result<LanSavings?, Error>) -> LanSavings? {
        guard answered else { return nil }
        switch fetched {
        case .success(let lan): return lan
        case .failure: return last
        }
    }

    static func decode(_ data: Data) -> LanSavings? {
        guard let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let servers = json["servers"] as? [[String: Any]],
              let combinedJSON = json["combined"], JSONSerialization.isValidJSONObject(combinedJSON),
              let combinedData = try? JSONSerialization.data(withJSONObject: combinedJSON),
              let combined = SavingsReport.decode(combinedData) else { return nil }
        let macs = servers.map { s -> Mac in
            let report = (s["report"]).flatMap { r in
                JSONSerialization.isValidJSONObject(r) ? (try? JSONSerialization.data(withJSONObject: r)).flatMap(SavingsReport.decode) : nil
            }
            return Mac(name: s["name"] as? String ?? "", isSelf: s["self"] as? Bool ?? false, cost: report?.totals.cost,
                       unavailable: s["unavailable"] as? String, sameTallyAs: s["sameTallyAs"] as? String)
        }
        return LanSavings(combined: combined, macs: macs)
    }
}
