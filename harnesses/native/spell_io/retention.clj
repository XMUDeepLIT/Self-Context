;; Run-owned I/O instrumentation; no policy, prompt, provider response or tool changes.
(ns self-context.spell-retention
  (:require [clojure.java.io :as io]
            [spell.trace :as trace]
            [spell.provider :as provider]
            [spell.io :as spell-io]))

(def root (io/file (or (System/getenv "SPELL_RETENTION_DIR") "/logs/agent/spell-retention")))
(.mkdirs root)
(def stop-file (io/file (.getParentFile root) "spell-retention.stop"))
(def lock (Object.))
(def sequence-id (atom 0))
(def stopping? (atom false))

(defn printable [value]
  ;; EDN keeps actual native objects readable without inventing successful results.
  (binding [*print-length* nil *print-level* nil] (pr-str value)))

(defn append! [event]
  (locking lock
    (let [record (assoc event :seq (swap! sequence-id inc) :time-ms (System/currentTimeMillis))]
      ;; Each actual boundary is flushed and synced BEFORE invoking work.
      (with-open [stream (java.io.FileOutputStream. (io/file root "events.ednlog") true)]
        (.write stream (.getBytes (str (printable record) "\n") "UTF-8"))
        (.sync (.getFD stream))))))

(defn snapshot! [state]
  (locking lock
    (let [target (.toPath (io/file root "trace-checkpoint.edn"))
          temporary (.toPath (io/file root "trace-checkpoint.tmp"))]
      (with-open [stream (java.io.FileOutputStream. (.toFile temporary))]
        (.write stream (.getBytes (printable state) "UTF-8"))
        (.sync (.getFD stream)))
      (java.nio.file.Files/move temporary target
        (into-array java.nio.file.CopyOption
                    [java.nio.file.StandardCopyOption/ATOMIC_MOVE
                     java.nio.file.StandardCopyOption/REPLACE_EXISTING])))))

(defn allow-work! []
  (when (or @stopping? (.exists stop-file))
    (throw (ex-info "Actor cancelled; I/O gate closed" {:type :actor-cancelled}))))

(defn invoke! [kind name args f]
  (allow-work!)
  (let [id (str (java.util.UUID/randomUUID))]
    (append! {:event :begin :kind kind :invocation id :name name :arguments args
              :node-id trace/*trace-node-id*})
    (try
      (let [result (f)]
        (append! {:event :return :kind kind :invocation id :result result})
        result)
      (catch Throwable error
        (append! {:event :error :kind kind :invocation id
                  :class (.getName (class error)) :message (.getMessage error)
                  :data (ex-data error)})
        (throw error)))))

;; Actual trace atom changes, including node BEGIN before provider work. Do not
;; call complete-node! here: an unfinished node must remain unfinished.
(let [original trace/new-trace]
  (alter-var-root #'trace/new-trace
    (constantly
      (fn []
        (let [state (original)]
          (add-watch state ::checkpoint
            (fn [_ _ _ after]
              (append! {:event :trace-checkpoint :trace after})
              (snapshot! after)))
          (snapshot! @state)
          state)))))

;; Wrap the concrete provider factory rather than the protocol dispatch Var:
;; compiled protocol calls can bypass an altered dispatch Var. plain-text-provider
;; is wrapped too, so leaf calls retain real inputs, errors and tracked usage.
(declare wrap-provider)
(defn wrap-provider [delegate]
  (reify provider/LLMProvider
    (call-llm [this prompt] (provider/call-llm this prompt {}))
    (call-llm [_ prompt opts]
      (invoke! :model :openai-chat-tc
        {:prompt prompt :opts opts
         :provider-parameters (select-keys delegate [:model :max-tokens :request-timeout-sec :extra-body])}
        (fn []
          (try
            (provider/call-llm delegate prompt opts)
            (finally
              (append! {:event :provider-usage-checkpoint
                        :usage (when provider/*usage* @provider/*usage*)}))))))
    (plain-text-provider [_] (wrap-provider (provider/plain-text-provider delegate)))
    (supports-prefill [_ opts] (provider/supports-prefill delegate opts))))
(let [original provider/openai-chat-tc-provider]
  (alter-var-root #'provider/openai-chat-tc-provider
    (constantly (fn [& args] (wrap-provider (apply original args))))))

;; IO namespace maps capture function values at require-time. Replace those
;; values (not tool definitions/docs or interpreter behavior) before api loads.
;; Record the actual invocation/result, never infer effects from program text.
(let [originals (into {} (for [[key value] spell-io/io-namespace :when (fn? value)]
                           [value (fn [& args]
                                    (invoke! :tool (str "io/" (name key)) args
                                      #(apply value args)))]))]
  (doseq [[_ variable] (ns-publics 'spell.io)]
    (let [value @variable]
      (cond
        (contains? originals value) (alter-var-root variable (constantly (get originals value)))
        (and (map? value) (contains? value :short-docs))
        (alter-var-root variable
          (fn [namespace-map]
            (into {} (for [[key item] namespace-map]
                       [key (get originals item item)]))))))))

(.addShutdownHook (Runtime/getRuntime)
  (Thread. ^Runnable
    (fn []
      (reset! stopping? true)
      ;; Only descendants of this exact JVM, never unrelated sandbox processes.
      ;; Native io/sh may be blocked in an external command when cancellation hits.
      (with-open [children (.descendants (java.lang.ProcessHandle/current))]
        (doseq [child (reverse (vec (iterator-seq (.iterator children))))]
          (.destroyForcibly ^java.lang.ProcessHandle child)))
      (append! {:event :jvm-shutdown :stop-requested (.exists stop-file)
                :incomplete-invocations :unknown-unless-return-or-error-recorded}))))
(append! {:event :recording-start :schema 1 :entrypoint :spell.benchmark-api
          :final-response-synthesized false})
