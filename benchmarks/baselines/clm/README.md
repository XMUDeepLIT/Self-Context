# Context Language Models

Fetch the CLM actor from the release root:

```sh
python scripts/vendor_baselines.py --fetch clm --destination external/clm
```

The fetch applies `patches/local.patch`. Use Harbor 0.16.1 and add
`external/clm/clm` to the actor's `PYTHONPATH`.
`skills.stage_skill(destination, BCP_SEARCH_URL)` stages the BCP retrieval skill.
See [CLM setup](../../docs/baselines.md#clm-installation-and-retrieval-skills)
and [BCP runtime setup](../../docs/bcp-clm.md).
CLM uses [CC BY-NC 4.0](LICENSE); retain its [NOTICE](NOTICE).
