//! The serve's usage ledger, for the request path that counts into it and the routes that read it.

const Ledger = @import("ledger.zig").Ledger;

/// Set once by `serve()` and never freed: a stream released after the serve returns still counts into it.
pub var ledger: ?*Ledger = null;
