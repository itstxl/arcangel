# TODO: xe P2P between the two Arc Pro B70s (for 2026-12-02)

Context: `xe` (kernel 7.3.5-zabbly+) refuses P2P between the two B70s:

    xe 0000:04:00.0: cannot be used for peer-to-peer DMA as the client and
    provider (0000:09:00.0) do not share an upstream bridge or whitelisted
    host bridge

ArcAngel still works without it (host-mode TP exchanges, ~151 tok/s decode with
spec on 2x B70 — see RESULTS.md), so this is a performance/completeness item,
not a blocker.

## Where the check lives (kernel side)

- Driver: `drivers/gpu/drm/xe/` — the message comes from the P2P support check that
  walks the PCI hierarchy looking for a common upstream bridge that is
  whitelisted (see the P2P support function in `xe_pci.c` / `xe_gt.c` in
  kernel 7.3.x; the whitelist is compiled in).
- Both B70s sit behind onboard root ports `8086:e2ff` (bridges 02:00.0 and
  07:00.0) — a non-Intel-CPU root complex (this is a custom Arrow Lake board),
  which is why the stock whitelist doesn't cover it.
- Runtime knobs to check first:
  - `iommu` mode (P2P DMA checks interact with IOMMU; check
    `/sys/kernel/iommu_groups/` layout — are the two B70s in the same group?)
  - module params of `xe` (modinfo xe | grep -i p2p)
  - `CONFIG_XE_P2P` / related Kconfig in the running kernel
- If the whitelist is the only gate, a kernel patch adding the board's root
  port (8086:e2ff) to the P2P whitelist, or using a newer xe where P2P support
  is auto-detected (ACS check) instead of whitelisted, is the fix. Needs a
  custom kernel build — do it on a dedicated window (LLM must be stopped;
  a reboot may be involved, so do it deliberately, not mid-session).

## ArcAngel side

- `ARCANGEL_TP_P2P=0` exists (never probe P2P) — with xe fixed, the default
  probe should start succeeding and TP exchange would move from host-memory
  bounce to direct GPU-to-GPU (lower latency per expert/wo exchange).
- Also worth re-testing EVENT mode once P2P works: the EVENT crash
  (cmdlist_hw.inl:3748 abort, CAT errors on bcs/ccs) happened while the
  exchange was already in host-memory fallback — P2P may sidestep the exact
  mapping that faults. Verify with the window scripts.

## Safety notes

- Any kernel/xe change = dedicated maintenance window: stop LLM, change, test
  (experiment/dual-tp-window2.sh), restart LLM; keep the previous kernel
  bootable as fallback (grub).
- Do NOT change the running kernel mid-conversation; the agent itself is
  served by the LLM on these GPUs.
