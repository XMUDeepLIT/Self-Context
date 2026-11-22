# SPELL

Build the offline runtime with Java 21 and Clojure CLI from the release root:

```sh
bash baselines/spell/build_bundle.sh
```

Set `SELF_CONTEXT_SHIM`, `SELF_CONTEXT_API_BASE`, and `OPENAI_API_KEY` before actor
import. `resources.validate_resources(environment, bundle_path)` checks the
bundle, shim, endpoint, and credential. Keep the BCP adapter's relative paths together.
See [resource setup](../../docs/baselines.md#spell-resources) and
[experiment commands](../../docs/running.md) for `--method spell`.
SPELL sources use [MIT](upstream/LICENSE).
