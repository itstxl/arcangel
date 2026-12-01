# TODO: xe/PCIe P2P between the two Arc Pro B70s (for 2026-12-02)

Context: `xe` (kernel 7.3.5-zabbly+) refuses P2P between the two B70s:

    xe 0000:04:00.0: cannot be used for peer-to-peer DMA as the client and
    provider (0000:09:00.0) do not share an upstream bridge or whitelisted
    host bridge

ArcAngel works without P2P (host-mode TP, ~151 tok/s decode with spec on 2x B70,
see RESULTS.md), so this is a performance item, not a blocker.

## Our exact topology (measured)

```
00:00.0  Host bridge  8086:7d1a  (Arrow Lake Core Ultra 200S, ASUS board)
├── 02:00.0  root port 8086:e2ff  → 04:00.0  Arc Pro B70 (8086:e223) [+ 05:00.0 HDA e2f7]
└── 07:00.0  root port 8086:e2ff  → 09:00.0  Arc Pro B70 (8086:e223) [+ 0a:00.0 HDA e2f7]
```

- `iommu=pt` (passthrough) on the kernel cmdline — IOMMU is NOT the blocker.
- B70s in separate IOMMU groups (20 / 26), separate root ports, no shared
  PCIe switch. Peer TLPs would have to traverse the 7d1a host bridge.
- No runtime `p2p` module param on xe — the gate is compiled in.

## Where the gate is (measured from upstream source)

- The check is in **`drivers/pci/p2pdma.c`** (called by xe via
  `pci_p2pdma_distance()`), not in the xe driver itself.
- Two devices that don't share an upstream bridge are only allowed if the
  host bridge is in `pci_p2pdma_whitelist[]` (vendor/device + REQ_SAME_HOST_BRIDGE).
- Whitelisted today: Xeon E5/E7, client Haswell, Sky Lake-E root ports,
  Xeon server CPUs. AMD Zen+ is blanket-enabled (`cpu_supports_p2pdma()`).
- The Arrow Lake 7d1a host bridge is NOT in the list → refusal.

## THE KEY FINDING (intel/compute-runtime#935, closed 2026-08-20)

Same hardware class, same refusal, fully investigated upstream
(repro repo: github.com/TSUMUGI-XE/b70-dual-tp2):

1. **Forcing the whitelist on a consumer Intel RC (Rocket Lake-S 8086:4c43)
   yields SILENT CORRUPTION, not working P2P**: the kernel then allows the
   mapping, the L0 copy returns ZE_RESULT_SUCCESS, but the destination buffer
   comes back all-0xFFFFFFFF — a PCIe Unsupported-Request from the root
   complex. Host-staged copies are correct. => the consumer RC silicon does
   not route cross-root-port peer TLPs; the kernel refusal is protecting us.
2. **Working paths** (measured upstream):
   - Both B70 under one **PCIe switch** (Broadcom PEX880xx) **with ACS
     redirect disabled** on the switch's downstream ports → checksums clean,
     ~28.5 GB/s unidir / ~56 GB/s bidir peer; real vLLM TP=2 serving on top
     (~919 tok/s aggregate at N=64, ~2.5x single card).
   - **AMD Zen+ host** → clean P2P (kernel blanket-trusts AMD; verified on
     AM5/EPYC by third parties in the thread).
   - Whitelisted Xeon platforms.
3. Unrelated downstream symptom for reference: vllm-project/vllm#41663
   (dual-B70 TP=2 on the same HW).

## Implication for us

- **Do NOT just add 7d1a to the whitelist and run.** If Arrow Lake-S RC
  behaves like Rocket Lake-S RC, we'd get silent corruption of TP exchange
  data = garbage generations, not a crash. Worse than the refusal.
- **The correct experiment (dedicated window, LLM stopped):**
  1. Patch `drivers/pci/p2pdma.c`: add `{PCI_VENDOR_ID_INTEL, 0x7d1a,
     REQ_SAME_HOST_BRIDGE}` to `pci_p2pdma_whitelist[]` (2 lines). Build
     kernel module or full kernel; keep the stock 7.3.5 kernel as fallback
     boot (grub).
  2. Boot it, and run the **checksum-verifying** P2P probe from
     TSUMUGI-XE/b70-dual-tp2 (repro/b70_p2p_copy_probe.cpp) — NOT a plain
     success-code check.
  3. If checksums PASS (and measure bandwidth): P2P is real on this board →
     retest ArcAngel EVENT mode (it may now map peer buffers directly) and
     bench the gain; file the whitelist patch upstream (linux-pci ML) with
     our measurements.
  4. If checksums FAIL: the 7d1a RC doesn't route peer TLPs either → stock
     kernel is correct; document as board limitation; P2P options become a
     PCIe switch (needs ACS-off) or an AMD host.
- Related but separate: the ArcAngel EVENT-mode crash (cmdlist_hw.inl:3748,
  CAT errors on bcs/ccs) happened WITH the P2P refusal (host-memory fallback
  exchange). It is a different bug; P2P may change the exchange path enough
  to sidestep it, but the crash needs its own analysis (see RESULTS.md).

## Safety

- Kernel change = dedicated maintenance window: stop LLM (it runs on these
  GPUs), swap kernel, test, restore; verify grub falls back to 7.3.5 on
  panic. Never mid-conversation — the agent is served by the LLM.
- `vram_bar_size` and `wedged_mode` exist as xe params if needed for
  debugging (no p2p param).
