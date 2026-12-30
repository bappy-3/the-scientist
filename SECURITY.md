# Security

The Scientist runs experiment code, some of it written by a language model, so sandbox escapes matter most.
Also relevant: leaking API keys, reading files outside the project, and records that can be altered without
`scientist verify` noticing.

**Report privately** through the repository's Security tab, "Report a vulnerability". If that button is missing,
open an issue asking for a private contact, without details.

Only the latest version on `main` is fixed.

Known limits are listed under "Safety and privacy" in the [README](README.md#safety-and-privacy). On systems
without `sandbox-exec` or `bwrap` there is no sandbox.
