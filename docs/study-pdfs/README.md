# 10-411 Study Reference PDFs (Weeks 1–11)

Compact 2-page US Letter reference sheets matching the CMU 10-411 Week 1 layout, color palette, and UIR syntax (`https://10-411.com/`).

| Week | PDF | Topic |
|---|---|---|
| 1 | [week01.pdf](week01.pdf) | UOps, vocabulary, grammar & scalar ALU reference (original 10-411 draft) |
| 2 | [week02.pdf](week02.pdf) | Memory ordering, `extern`/`alloc`/`load`/`store`/`after`, forks & WAR |
| 3 | [week03.pdf](week03.pdf) | Loops (`range`/`end`), `f32`, `recip`/`bitcast`, C99 codegen & runtime |
| 4 | [week04.pdf](week04.pdf) | Rangeify, `reduce`, `expand`, `stage` & kernel materialization |
| 5 | [week05.pdf](week05.pdf) | Movement ops (`reshape`/`permute`/`pad`/`shrink`/`flip`) & index algebra |
| 6 | [week06.pdf](week06.pdf) | Autodiff (`gradient`/`detach`), VJP table, bufferization & compile cache |
| 7 | [week07.pdf](week07.pdf) | Memory hierarchies, `LOCAL`/`THREAD`/`UPCAST`, roofline & schedule fuzzing |
| 8 | [week08.pdf](week08.pdf) | GPUs (`GLOBAL`/`LOCAL`), NVRTC + `_v2` CUDA API, tensor cores & flash attention |
| 9 | [week09.pdf](week09.pdf) | Multi-GPU placement (`Sharded`/`Partial`), `REDISTRIBUTE` & ring all-reduce |
| 10 | [week10.pdf](week10.pdf) | Formal verification, SMT/Z3 translation validation & unsound-rule catalogue |
| 11 | [week11.pdf](week11.pdf) | LLM-based optimization loop, `@jit` + symbolic `VAR`, decode & training SOTA |

Regenerate Weeks 2–11:

```bash
python docs/study-pdfs/build_pdfs.py
```
