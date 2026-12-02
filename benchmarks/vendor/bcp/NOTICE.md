# BrowseComp-Plus data support

`src/bm25.py`, `src/common.py` and `src/build_bcp.py` derive from the local
`tool-efficient-pre-big/src` implementation. Source references, dataset revisions
and tokenizer identities are listed in `../../configs/provenance/bcp_sources.json`.
See `../../../docs/browsecomp-plus.md` for setup.

Benchmark authors: Zijian Chen et al., *BrowseComp-Plus: A More Fair and
Transparent Evaluation Benchmark of Deep-Research Agent* (2025):
https://arxiv.org/abs/2508.06600 and https://github.com/texttron/BrowseComp-Plus.
The Tevatron dataset cards declare MIT; retain their licenses when downloading.
Corpus web content remains subject to its underlying rights. Licensing of the
local implementation is pending author confirmation.
