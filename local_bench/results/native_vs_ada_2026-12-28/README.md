# Native Blackwell code against compute capability 8.9 code on one RTX 5090 (2026-12-28)

Both versions are Basalt 0.11.0, commit 748fcaa91 (fork_4090). "Native" is the normal build: the card runs its sm_120 code.
"8.9" is a scratch build whose device code is 8.9 PTX, compiled by the driver; every version query answers 8.9, so the
engine takes the paths of an RTX 4090, and all 170 SMs are reported. It shows what the Blackwell paths gain on this card,
not how fast a 4090 is. The native binary was built just before the merge was committed, so its files say
"99d9ece0e5-dirty"; the engine source is the same.

- Card: 600 W limit, driver 621.47, 931 MiB VRAM in use before the runs. CPU Ryzen 7 9800X3D, RAM DDR5-4800 ECC.
- `basalt-bench`, int8 KV, seed 1, context sized by the bench (66K). Order per pack: native, 8.9, 8.9, native, each a fresh
  process, after an uncounted warm-up of the 8.9 build. No browser, game or video; the video decoder stayed idle.
- Two runs of one version differ by up to 4.0 % (5 of 48 pairs by more than 1 %).

## Qwen3.8-Flash-Next (NVFP4, about 62 % of the experts in RAM)

| tok/s | Native run 1 | Native run 2 | 8.9 run 1 | 8.9 run 2 | Native / 8.9 |
|---|---|---|---|---|---|
| Decode, all three texts | 333.8 | 336.7 | 305.8 | 302.8 | 1.10x |
| Decode, conversation | 207.2 | 204.5 | 190.3 | 190.5 | 1.08x |
| Decode, structured | 410.7 | 418.8 | 372.5 | 371.7 | 1.11x |
| Decode, essay | 219.7 | 217.6 | 185.0 | 192.6 | 1.16x |
| Decode, conversation, drafting off | 151.9 | 150.4 | 125.1 | 127.2 | 1.20x |
| Prompt 2K | 2,125 | 2,127 | 2,110 | 2,108 | 1.01x |
| Prompt 16K | 9,718 | 9,724 | 7,445 | 7,415 | 1.31x |
| Prompt 64K | 11,600 | 11,642 | 9,000 | 9,010 | 1.29x |

| Decode step (ms per window, mean of two runs) | Native | 8.9 | 8.9 / native | Tokens per window, native / 8.9 |
|---|---|---|---|---|
| Conversation | 13.21 | 15.05 | 1.14x | 2.73 / 2.87 |
| Structured | 18.77 | 20.91 | 1.11x | 7.78 / 7.78 |
| Essay | 10.30 | 11.85 | 1.15x | 2.25 / 2.24 |

## Qwen4-35B-A3B (NVFP4, all experts on the card)

| tok/s | Native run 1 | Native run 2 | 8.9 run 1 | 8.9 run 2 | Native / 8.9 |
|---|---|---|---|---|---|
| Decode, all three texts | 1,080 | 1,081 | 482.3 | 482.1 | 2.24x |
| Decode, conversation | 647.4 | 646.5 | 316.6 | 316.3 | 2.04x |
| Decode, structured | 1,450 | 1,451 | 577.5 | 577.4 | 2.51x |
| Decode, essay | 542.5 | 544.1 | 286.9 | 286.7 | 1.89x |
| Decode, conversation, drafting off | 348.1 | 346.8 | 206.6 | 206.8 | 1.68x |
| Prompt 2K | 11,658 | 11,658 | 7,104 | 7,128 | 1.64x |
| Prompt 16K | 28,851 | 28,702 | 15,958 | 16,112 | 1.79x |
| Prompt 64K | 34,842 | 34,678 | 19,265 | 19,237 | 1.81x |

| Decode step (ms per window, mean of two runs) | Native | 8.9 | 8.9 / native | Tokens per window, native / 8.9 |
|---|---|---|---|---|
| Conversation | 4.31 | 8.01 | 1.86x | 2.80 / 2.54 |
| Structured | 5.13 | 12.89 | 2.51x | 7.45 / 7.45 |
| Essay | 4.12 | 7.31 | 1.78x | 2.24 / 2.10 |

## Muse Glimmer 1.5 30B (NVFP4, dense, all on the card)

| tok/s | Native run 1 | Native run 2 | 8.9 run 1 | 8.9 run 2 | Native / 8.9 |
|---|---|---|---|---|---|
| Decode, all three texts | 825.7 | 823.2 | 583.0 | 581.1 | 1.42x |
| Decode, conversation | 286.7 | 286.2 | 264.3 | 263.0 | 1.09x |
| Decode, structured | 1,859 | 1,850 | 1,195 | 1,193 | 1.55x |
| Decode, essay | 231.0 | 230.5 | 168.2 | 167.5 | 1.37x |
| Decode, conversation, drafting off | 94.2 | 94.2 | 76.9 | 76.8 | 1.23x |
| Prompt 2K | 16,250 | 16,250 | 3,036 | 3,040 | 5.35x |
| Prompt 16K | 14,853 | 14,800 | 3,120 | 3,137 | 4.74x |
| Prompt 64K | 10,870 | 10,825 | 2,889 | 2,892 | 3.75x |

| Decode step (ms per window, mean of two runs) | Native | 8.9 | 8.9 / native | Tokens per window, native / 8.9 |
|---|---|---|---|---|
| Conversation | 13.47 | 17.92 | 1.33x | 3.87 / 4.73 |
| Structured | 18.03 | 24.20 | 1.34x | 33.44 / 28.90 |
| Essay | 13.38 | 17.88 | 1.34x | 3.09 / 3.00 |

## Notes

- The two versions round differently, so they write different texts with different draft acceptance. Tokens per second mix
  both; the time per decode step compares the code alone.
- Causes, from the logs and the code, not measured one by one: native code queues dependent launches in every decode
  window, 8.9 has none; Flash-Next's prompt experts use the fused NVFP4 kernels only on native; Muse Glimmer's prompt
  products run on 4-bit tensor cores only on native. Flash-Next's RAM experts run on the CPU in both versions.
- Odd: Muse Glimmer's 8.9 prompt speed at 16K is barely above the 2,970 tok/s of a real RTX 4090 (450 W, Basalt
  0.10.0+75), though decoding without drafts is well above it (77 against 41). Cause not looked for.

## Files

The raw data (one JSON per run, engine and draft logs, power and clocks every second) and the setup files hold local paths
and are not in the repository.
