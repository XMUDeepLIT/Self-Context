#!/bin/bash
# Build an offline, self-contained Spell runtime bundle for Terminal-Bench task containers:
#   bundle/spell/{src,resources,config,data,deps.edn}   Spell sources with local patches
#   bundle/spell/classes                                AOT-compiled spell.* namespaces (fast start on 1 CPU)
#   bundle/spell/lib/*.jar                              Maven deps (clojure, data.json, jsoup, ...)
#   bundle/spell/jre                                    jlink'd Java 21 runtime (glibc x86_64)
#   bundle/spell/bin/spell-bench                        launcher: java -cp ... clojure.main -m spell.benchmark-api
# Result: bundle/spell-bundle.tar (uploaded by spell_tb_agent.py, unpacked to /opt/spell).
# No apt/curl/maven inside the task container. All TB-2.1 base images are glibc.
set -euo pipefail
SB="$(cd -- "$(dirname -- "$0")" && pwd)"
# Requires Java 21 and the Clojure CLI on PATH.
SRC=$SB/upstream
B=$SB/bundle
rm -rf $B && mkdir -p $B/spell/lib $B/spell/bin
cd $SRC
cp -r deps.edn src resources config $B/spell/
mkdir -p $B/spell/data && cp data/pricing.edn $B/spell/data/
# deps jars
for j in $(clojure -Spath | tr ':' '\n' | grep '\.jar$'); do cp "$j" $B/spell/lib/; done
# AOT: compile every spell.* namespace into classes/
mkdir -p $B/spell/classes
NSES=$(cd src && find spell -name '*.clj' | sed -e 's/\.clj$//' -e 's#/#.#g' -e 's/_/-/g' | sort)
CP="$B/spell/classes:$B/spell/src:$B/spell/resources:$B/spell/config/spl-lib:$B/spell/lib/*"
java -cp "$CP" -Dclojure.compile.path=$B/spell/classes clojure.main -e "
(doseq [n '[$NSES]]
  (try (compile n) (catch Throwable t (println \"AOT skip\" n (.getMessage t)))))"
# jlink a small JRE (modules Clojure + java.net.http + XML/YAML/jsoup need)
jlink --add-modules java.base,java.net.http,java.logging,java.xml,java.sql,java.naming,java.management,java.desktop,java.scripting,java.instrument,jdk.unsupported,jdk.crypto.ec,jdk.zipfs,jdk.charsets,jdk.localedata \
  --strip-debug --no-man-pages --no-header-files --compress=zip-6 --output $B/spell/jre
cat > $B/spell/bin/spell-bench <<'SH'
#!/bin/sh
# Spell benchmark API (JSON request on stdin -> JSON response on stdout), offline bundle.
R=/opt/spell   # stay in the caller's cwd: Spell io/sh runs commands in user.dir (the task WORKDIR)
exec "$R/jre/bin/java" ${SPELL_JAVA_OPTS:--Xmx1g -XX:+UseSerialGC -XX:TieredStopAtLevel=1 -Xss8m} \
  -cp "$R/classes:$R/src:$R/resources:$R/config/spl-lib:$R/lib/*" \
  clojure.main -m spell.benchmark-api "$@"
SH
chmod +x $B/spell/bin/spell-bench
(printf '%s\n' '29cc920158124747022a6e5bc607c59ffd1e89ff + local patches; see configs/provenance/baseline_sources.json') > $B/spell/BUNDLE_VERSION
tar -C $B -cf $B/spell-bundle.tar spell
ls -la $B/spell-bundle.tar; du -sh $B/spell/{jre,lib,classes}
