import SwiftUI

/// Settings ▸ Savings: the server's own tally of what its requests would have cost on the official APIs.
/// Live from `/v1/usage` while the server answers, else the snapshot it left in `usage.json` (the same body),
/// so no price logic lives in the app.
struct SavingsSectionContent: View {
    @EnvironmentObject var server: ServerManager
    @State private var reading: SavingsReport.Reading = .missing
    @State private var source = SavingsReport.Source.serverStopped
    @State private var windowVisible = true
    @State private var confirmReset = false
    @State private var resetError: String?

    private struct PollKey: Equatable {
        let running: Bool
        let visible: Bool
    }

    private var running: Bool { server.status == .running }

    private var report: SavingsReport? {
        if case .report(let r) = reading, !r.isEmpty { return r }
        return nil
    }

    var body: some View {
        SearchableRow(searchText: ["Savings", "Saved versus the official API prices", "Reset Savings…"]) {
            VStack(alignment: .leading, spacing: 14) {
                header
                if let resetError {
                    Text(verbatim: resetError)
                        .font(.app(.annotation))
                        .foregroundStyle(.red)
                        .fixedSize(horizontal: false, vertical: true)
                }
                if let report {
                    SavingsModelTable(report: report)
                    footnote(report)
                } else {
                    empty
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .background(WindowVisibility { windowVisible = $0 })
        // Restarts when the server starts or stops, and idles while the window cannot be seen.
        .task(id: PollKey(running: running, visible: windowVisible)) { await poll() }
        .confirmationDialog("Reset savings?", isPresented: $confirmReset, titleVisibility: .visible) {
            Button(role: .destructive) { Task { await reset() } } label: { Text("Reset").font(.app(.body)) }
            Button(role: .cancel) { } label: { Text("Cancel").font(.app(.body)) }
        } message: {
            Text(verbatim: SavingsReport.resetWarning(serverRunning: running))
        }
    }

    // MARK: - Pieces

    private var header: some View {
        HStack(alignment: .top, spacing: 12) {
            VStack(alignment: .leading, spacing: 4) {
                Text("Saved versus the official API prices")
                    .font(.app(.rowTitle))
                Text(verbatim: SavingsFormat.money(report?.totals.cost ?? 0, currency: report?.currency ?? "USD"))
                    .font(.app(.title2, weight: .semibold))
                    .monospacedDigit()
                if let line = provenance {
                    Text(verbatim: line)
                        .font(.app(.annotation))
                        .foregroundStyle(.secondary)
                }
            }
            Spacer(minLength: 12)
            Button(role: .destructive) {
                confirmReset = true
            } label: {
                Label("Reset Savings…", systemImage: "arrow.counterclockwise").font(.app(.body))
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
            .disabled(!reading.canReset)
        }
    }

    /// Where the numbers come from and how old they are.
    private var provenance: String? {
        guard let report else { return nil }
        var parts: [String] = []
        if let since = report.since { parts.append(L10n.format("Since %@", SavingsFormat.date(since))) }
        if let line = SavingsReport.statusLine(source, updated: report.updated) { parts.append(line) }
        return parts.isEmpty ? nil : parts.joined(separator: " · ")
    }

    private var empty: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("No savings recorded yet. Each request the server serves is priced at the official API rate for its model.")
                .font(.app(.explainer))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            Text(Self.counted)
                .font(.app(.annotation))
                .foregroundStyle(.tertiary)
                .fixedSize(horizontal: false, vertical: true)
            if reading == .unreadable {
                Text("The saved tally could not be read; it may come from a newer version of mlx-serve.")
                    .font(.app(.annotation))
                    .foregroundStyle(.tertiary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private static let counted: LocalizedStringKey =
        "Includes requests cancelled or failed after their prompt was processed, and requests from LAN peers served by this Mac."

    private func footnote(_ report: SavingsReport) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(Self.counted)
            if let checked = report.checked {
                Text(L10n.format("Prices are per 1M tokens, from each provider's price list as checked on %@. Prompt counts uncached tokens; Generated includes reasoning.",
                                 SavingsFormat.date(checked)))
            }
            if report.totals.unpricedRequests > 0 {
                Text(L10n.format("%lld requests went to models with no official price; they count as $0.",
                                 report.totals.unpricedRequests))
            }
        }
        .font(.app(.annotation))
        .foregroundStyle(.tertiary)
        .fixedSize(horizontal: false, vertical: true)
    }

    // MARK: - Data

    private func poll() async {
        guard windowVisible else { return }
        while !Task.isCancelled {
            await refresh()
            // A stopped server's snapshot does not change; only a running one is worth asking again.
            guard running else { return }
            try? await Task.sleep(for: .seconds(5))
        }
    }

    private func refresh() async {
        var next = SavingsReport.Reading.missing, answered = false
        if running, let fetched = try? await server.api.fetchSavings(port: server.port) {
            next = .report(SavingsReport.live(fetched))
            answered = true
        } else {
            next = SavingsReport.read()
        }
        let nextSource = SavingsReport.Source(running: running, answered: answered)
        // Store only what moved: an equal assignment still redraws the form. A changed tally retires a reset error.
        if next != reading {
            reading = next
            if resetError != nil { resetError = nil }
        }
        if nextSource != source { source = nextSource }
    }

    private func reset() async {
        resetError = nil
        var failure: String?
        if running {
            do { _ = try await server.api.fetchSavings(port: server.port, reset: true) }
            catch { failure = L10n.format("Could not reset savings: %@", error.localizedDescription) }
        } else {
            // flock waits for a server mid-write: off the main actor.
            do { try await Task.detached { try SavingsReport.resetFile(at: SavingsReport.defaultFile, now: Date()) }.value }
            catch { failure = L10n.format("Could not reset savings: %@", error.localizedDescription) }
        }
        await refresh()
        // Set after this refresh, which would clear it: the next tally that changes does.
        resetError = failure
    }
}

/// One row per model plus a total, in the usage dashboard's table style.
private struct SavingsModelTable: View {
    let report: SavingsReport

    var body: some View {
        Grid(alignment: .trailing, horizontalSpacing: 14, verticalSpacing: 10) {
            GridRow {
                Text("Model").gridColumnAlignment(.leading)
                Text("Requests")
                Text("Prompt")
                Text("Cached")
                Text("Generated")
                Text("Cost")
            }
            .font(.app(.annotation))
            .foregroundStyle(.secondary)
            Divider().gridCellUnsizedAxes(.horizontal)
            ForEach(report.models) { row($0) }
            Divider().gridCellUnsizedAxes(.horizontal)
            GridRow {
                Text("Total").font(.app(.rowTitle, weight: .semibold)).gridColumnAlignment(.leading)
                count(report.totals.requests)
                count(report.totals.promptTokens)
                count(report.totals.cachedTokens)
                count(report.totals.completionTokens)
                Text(verbatim: SavingsFormat.money(report.totals.cost, currency: report.currency)).fontWeight(.semibold)
            }
            .font(.app(.value))
            .monospacedDigit()
        }
    }

    private func row(_ r: SavingsReport.Row) -> some View {
        GridRow(alignment: .firstTextBaseline) {
            VStack(alignment: .leading, spacing: 3) {
                Text(verbatim: r.displayName)
                    .font(.app(.rowTitle))
                    .lineLimit(1)
                    .help(r.model)
                priceLine(r)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            // A GridRow hands its modifiers to each cell, so the first cell speaks for the row and the rest are hidden.
            .accessibilityElement(children: .combine)
            .accessibilityLabel(Text(verbatim: SavingsReport.accessibilityLabel(r, currency: report.currency)))
            Group {
                count(r.requests)
                count(r.promptTokens)
                count(r.cachedTokens)
                count(r.completionTokens)
                Text(verbatim: SavingsFormat.money(r.cost, currency: report.currency))
                    .foregroundStyle(r.priced ? .primary : .tertiary)
            }
            .accessibilityHidden(true)
        }
        .font(.app(.value))
        .monospacedDigit()
    }

    /// Whose price this row was costed at (linked to its source), on what basis, and the price book's note:
    /// a "nearest" price is an estimate, so its basis is shown, not hidden in a tooltip.
    @ViewBuilder
    private func priceLine(_ r: SavingsReport.Row) -> some View {
        if r.priced {
            let name = [r.provider, r.apiModel].compactMap { $0 }.joined(separator: " · ")
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 4) {
                    Text(r.isNearest ? "Nearest comparable" : "Official price")
                        .foregroundStyle(r.isNearest ? .orange : .secondary)
                    if let source = r.source {
                        Link(destination: source) { Text(verbatim: name) }.help(source.absoluteString)
                    } else {
                        Text(verbatim: name).foregroundStyle(.tertiary)
                    }
                }
                .lineLimit(1)
                if let note = r.note, !note.isEmpty {
                    Text(verbatim: note)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            .font(.app(.annotation))
        } else {
            Text("No official API price · counts as $0")
                .font(.app(.annotation))
                .foregroundStyle(.orange)
        }
    }

    /// Compact in the cell, exact on hover.
    private func count(_ n: Int64) -> some View {
        Text(verbatim: UsageFormat.compact(n)).help(ThroughputSnapshot.formatTokens(n))
    }
}
