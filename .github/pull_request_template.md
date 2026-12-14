## Summary
- What changed and why:

## Verification
- [ ] `cargo fmt --all --check`
- [ ] `cargo clippy --workspace --all-targets --locked -- -D warnings`
- [ ] `cargo test --workspace --locked`
- [ ] `sh scripts/check-zero-deps.sh && sh scripts/leak-scan.sh`
- [ ] Hardware exercised (or "CPU / CI only"):
