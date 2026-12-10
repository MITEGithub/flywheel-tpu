# Block-size heuristics

One note per operator: the production entry point, the cost, and which shapes use it. How to run the tool is `docs/heuristic_tool.md`, not here.

| operator | note |
|---|---|
| KDA prefill | [kda_block_heuristic.md](kda_block_heuristic.md) |
| GDN prefill | [gdn_block_heuristic.md](gdn_block_heuristic.md) |
| softmax forward, equal lengths | [fwd_block_heuristic.md](fwd_block_heuristic.md) |
| softmax forward, ragged batch | [fwd_varlen_block_heuristic.md](fwd_varlen_block_heuristic.md) |
| softmax backward | [bwd_block_heuristic.md](bwd_block_heuristic.md) |
| paged varlen attention | [paged_varlen_heuristic_design.md](paged_varlen_heuristic_design.md) |
| paged KV-cache decode | [kvcache_decode_block_heuristic.md](kvcache_decode_block_heuristic.md) |
| contiguous KV-cache decode | [contiguous_kvcache_heuristic_design.md](contiguous_kvcache_heuristic_design.md) |
| MLA decode | [mla_block_cost_model.md](mla_block_cost_model.md) |
| MLA prefill | [mla_prefill_cost_model.md](mla_prefill_cost_model.md) |

[mla_decode_block_heuristic.md](mla_decode_block_heuristic.md) is the same MLA decode model. `mla_block_cost_model.md` is the copy to keep.
