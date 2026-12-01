;; BrowseComp-Plus corpus tools for Spell (arXiv 2605.06898), exposed as the `bcp/` namespace.
;;
;; Same tools and semantics as every other BCP arm: each call goes to the host-side search
;; service (clm-baseline/bcp_search_service.py, :8490), which wraps self_context.engine.env_bcp's own
;; _search / _get_document -- same BM25 index, 512-token snippets, k capped at 20, 150-line
;; document windows cut at 4000 tokens. `finish` records the answer like CLM's finish command.
;;
;; Env (set per question by run_spell_bcp.py):
;;   SPELL_BCP_URL          search service base URL (default http://127.0.0.1:8490)
;;   SPELL_BCP_TOOL_LOG     JSONL file: one line per tool call (name, args, ok, infra)
;;   SPELL_BCP_ANSWER_FILE  file the last finish answer is written to
;; A service failure (connection / timeout / HTTP != 200 after retries) is logged as
;; "infra": the driver then treats the episode as a gap and re-runs it.

(ns spell-bcp.tools
  (:require [clojure.data.json :as json]
            [clojure.string :as str])
  (:import [java.net URI]
           [java.net.http HttpClient HttpClient$Version HttpRequest HttpRequest$BodyPublishers
                          HttpResponse$BodyHandlers]
           [java.time Duration]))

(defn- env [k default]
  (let [v (System/getenv k)] (if (str/blank? v) default v)))

(def ^:private base-url (delay (str/replace (or (System/getenv "SPELL_BCP_URL") (throw (ex-info "SPELL_BCP_URL is required" {}))) #"/$" "")))

(def ^:private client
  (delay (-> (HttpClient/newBuilder)
             (.version HttpClient$Version/HTTP_1_1)
             (.connectTimeout (Duration/ofSeconds 30))
             (.build))))

(def ^:private log-lock (Object.))

(defn- log! [m]
  (when-let [p (System/getenv "SPELL_BCP_TOOL_LOG")]
    (locking log-lock
      (spit p (str (json/write-str (assoc m :ts (System/currentTimeMillis))) "\n") :append true))))

(defn- post
  "POST args as JSON to the service; returns [ok? text]. Retries transport failures and
   non-200 replies (the service is shared by every arm; a hiccup is not the agent's doing)."
  [tool args]
  (loop [attempt 0]
    (let [r (try
              (let [req (-> (HttpRequest/newBuilder (URI/create (str @base-url "/" tool)))
                            (.timeout (Duration/ofSeconds 300))
                            (.header "Content-Type" "application/json")
                            (.POST (HttpRequest$BodyPublishers/ofString (json/write-str args)))
                            (.build))
                    resp (.send ^HttpClient @client req (HttpResponse$BodyHandlers/ofString))]
                (if (= 200 (.statusCode resp))
                  [true (.body resp)]
                  [false (str "HTTP " (.statusCode resp) ": " (subs (str (.body resp)) 0 (min 300 (count (str (.body resp))))))]))
              (catch Exception e [false (str (.getName (class e)) ": " (.getMessage e))]))]
      (if (or (first r) (>= attempt 4))
        r
        (do (Thread/sleep (* 2000 (inc attempt))) (recur (inc attempt)))))))

(defn- tool-call [tool args]
  (let [[ok text] (post tool args)]
    (log! {:tool tool :args args :ok ok :infra (not ok) :chars (count (str text))})
    (if ok
      text
      (throw (ex-info (str "bcp/" tool " service failure: " text) {:type :bcp-infra})))))

(defn search
  "Search the corpus. Returns {:ok true :err nil :out [{:docid :score :snippet} ...]}."
  ([query] (search query {}))
  ([query opts]
   (let [k (or (:k opts) (get opts "k"))
         args (cond-> {"query" (str query)} k (assoc "k" k))
         text (tool-call "search" args)]
     (if (str/starts-with? (str/triml text) "[")
       {:ok true :err nil :out (json/read-str text :key-fn keyword)}
       ;; "search returned no results." / "search error: empty query": same text as the other arms
       {:ok (str/starts-with? text "search returned no results") :err text :out []}))))

(defn get-document
  "Read a window of one document. Returns {:ok true :err nil :out text}."
  ([docid] (get-document docid {}))
  ([docid opts]
   (let [start (or (:start-line opts) (get opts "start_line"))
         n (or (:num-lines opts) (get opts "num_lines"))
         args (cond-> {"docid" (str docid)} start (assoc "start_line" start) n (assoc "num_lines" n))
         text (tool-call "get_document" args)]
     (if (str/starts-with? text "get_document error")
       {:ok false :err text :out nil}
       {:ok true :err nil :out text}))))

(defn finish
  "Submit the final, short answer. Returns the answer string."
  [answer]
  (let [a (str/trim (str answer))]
    (log! {:tool "finish" :args {"answer" a} :ok true :infra false})
    (when-let [p (System/getenv "SPELL_BCP_ANSWER_FILE")]
      (spit p (str a "\n")))
    a))

(def bcp-namespace
  {:short-docs "BrowseComp-Plus corpus: search, get-document, finish."
   :docs
   {:guide "BCP — research a fixed document corpus (the only source of evidence).

  (bcp/search query)                      — top 10 hits: {:ok true :out [{:docid :score :snippet} ...]}
  (bcp/search query {:k 20})              — up to k hits (k is capped at 20)
  (bcp/get-document docid)                — lines 1-150 of a document: {:ok true :out text}
  (bcp/get-document docid {:start-line 151 :num-lines 150})
  (bcp/finish answer)                     — submit the final short answer; returns it

Snippets are the head of each document. Long document windows are cut; ask for a later
:start-line to continue. Keep the answer as short as possible -- just the entity, number
or phrase asked for. Return (bcp/finish answer) as the program's final value."
    :search "Search the corpus. (bcp/search query) or (bcp/search query {:k n}); k defaults to 10, capped at 20. Returns {:ok true :err nil :out [{:docid :score :snippet} ...]}."
    :get-document "Read a window of one document. (bcp/get-document docid) or (bcp/get-document docid {:start-line n :num-lines m}); default lines 1-150. Returns {:ok true :err nil :out text} or {:ok false :err msg}."
    :finish "Submit the final short answer: (bcp/finish \"answer\"). Returns the answer string; return it as the program's final value."}
   :search search
   :get-document get-document
   :finish finish})
