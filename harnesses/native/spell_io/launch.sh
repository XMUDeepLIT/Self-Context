#!/bin/sh
# Run-owned bootstrap: original JVM options/classpath/entrypoint; only -i is new.
R=/opt/spell
exec "$R/jre/bin/java" ${SPELL_JAVA_OPTS:--Xmx1g -XX:+UseSerialGC -XX:TieredStopAtLevel=1 -Xss8m} \
  -cp "$R/classes:$R/src:$R/resources:$R/config/spl-lib:$R/lib/*" \
  clojure.main -i /opt/self-context-spell-io/retention.clj -m spell.benchmark-api "$@"
