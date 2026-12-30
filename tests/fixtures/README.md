# Test Fixtures Policy

All datasets and fixtures placed under `tests/fixtures/` must be **synthetic, public, or fully anonymized**.

- Never store real sensitive personal data, private client CSVs, credentials, or production secrets here.
- Fixtures are shared across automated tests (`T1`, `T2`) and domain verification for `D1–D4`, `P1–P4`, and `M1–M5`.
- Keep fixtures small, deterministic, and CPU-friendly for fast local test execution.
