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
        /// `promptTokens` excludes `cachedTokens`; `completionTokens` includes reasoning.
        var requests: Int64 = 0
        var promptTokens: Int64 = 0
        var cachedTokens: Int64 = 0
        var completionTokens: Int64 = 0
        var cost: Double = 0

        var id: String { model }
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

    /// nil for anything but a version-1 object; past that, a field that is missing or mistyped reads as nil or 0.
    static func decode(_ data: Data) -> SavingsReport? {
        guard let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              (json["version"] as? NSNumber)?.intValue == supportedVersion else { return nil }
        var report = SavingsReport()
        report.since = (json["since"] as? String).flatMap(instant)
        report.updated = (json["updated"] as? String).flatMap(instant)
        report.checked = (json["checked"] as? String).flatMap(day)
        report.models = (json["models"] as? [[String: Any]] ?? []).compactMap(row)
        if let t = json["totals"] as? [String: Any] {
            report.totals = Totals(requests: count(t["requests"]), promptTokens: count(t["promptTokens"]),
                                   cachedTokens: count(t["cachedTokens"]), completionTokens: count(t["completionTokens"]),
                                   cost: amount(t["cost"]), unpricedRequests: count(t["unpricedRequests"]))
        }
        return report
    }

    enum Reading: Equatable {
        case missing
        /// Corrupt, or written by a newer server.
        case unreadable
        case report(SavingsReport)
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
                   apiModel: j["apiModel"] as? String, source: (j["source"] as? String).flatMap(URL.init(string:)),
                   note: j["note"] as? String, requests: count(j["requests"]), promptTokens: count(j["promptTokens"]),
                   cachedTokens: count(j["cachedTokens"]), completionTokens: count(j["completionTokens"]),
                   cost: amount(j["cost"]))
    }

    // `as? NSNumber` rather than `as? Int64`: JSONSerialization hands back NSNumber, and a Bool is one too.
    private static func count(_ v: Any?) -> Int64 {
        guard let n = v as? NSNumber, !(v is Bool) else { return 0 }
        return n.int64Value
    }

    private static func amount(_ v: Any?) -> Double {
        guard let n = v as? NSNumber, !(v is Bool), n.doubleValue.isFinite else { return 0 }
        return n.doubleValue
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
    static func usd(_ x: Double, locale: Locale = .current) -> String {
        func style(_ digits: Int) -> FloatingPointFormatStyle<Double>.Currency {
            .currency(code: "USD").precision(.fractionLength(digits)).locale(locale)
        }
        guard x > 0, x.isFinite else { return 0.0.formatted(style(2)) }
        if x >= 0.01 { return x.formatted(style(2)) }
        if x < 0.0001 { return "<" + 0.0001.formatted(style(4)) }
        return x.formatted(style(4))
    }

    static func date(_ d: Date) -> String { d.formatted(date: .abbreviated, time: .omitted) }
    static func dateTime(_ d: Date) -> String { d.formatted(date: .abbreviated, time: .shortened) }
}
