# TB 2.1 actor-input project fixtures

`harnesses/native/tb_actor_attestations.py` retains only task IDs, relative
paths, file sizes and SHA-256 fingerprints from the independently gathered
portable `tb-project-fixtures.json` manifest. Its source-manifest SHA-256 is
recorded in that module. The audit compared the original TB 2.1 export with the
authoritative formal-run canonical export: all 76 fixture files and five
Dockerfiles were identical. No task/verifier source, credentials, absolute
source paths or Dockerfile excerpts are packaged here. Existing licenses and
baseline manifests are unchanged.

The exception covers only `environment/tests` in these five tasks:
`break-filter-js-from-html`, `circuit-fibsqrt`, `large-scale-text-editing`,
`overfull-hbox`, and `schemelike-metacircular-eval`.

Validation requires the exact task directory name, the attested Dockerfile,
and every fixture file's size and SHA-256. The exact directory/file inventory
is checked too: added files (including verifier material), extra empty
directories, missing files, changes and symlinks in the tree or its task-local
ancestors are rejected. Registered tasks are checked even after removal of the
`tests` tree. Only these verified directories named `tests` bypass the existing
TB actor leak check; `test.sh`, `solution.sh` and `task.json` retain their original
restrictions. Other tasks and QC receive no exception. There is no external
allowlist argument or user-selected enable flag. Validation reads bytes only.

Limitation: the supplied audit manifest contains Dockerfile SHA-256 bindings,
but no Dockerfile sizes or instruction/task.toml fingerprints. Consequently
those latter files retain the existing layout/schema checks, not new byte
identity checks. The validator supports additional instruction/configuration
fingerprints in packaged bindings if an independent audit supplies them later.
Task identity here means name + supplied source bindings + exact fixtures, not
a cryptographic claim about every file in the original task export. The existing
whole-asset digest manifest remains a separate required provisioning check.
Raw and canonical verifier shells differ according to the audit; this exception
does not attest their interchangeability or authorize copying them to actors.
