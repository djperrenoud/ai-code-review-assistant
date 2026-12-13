"""
Synthetic guideline-grounded training examples.

The scraped dataset can teach defect-finding register (its `bug` examples
are genuinely good) but it cannot teach security grounding - inspection of
its `security` category showed design discussions and encoding concerns
rather than actual vulnerabilities. It also never cites a guideline, so
training on it alone teaches the model that the retrieved context block is
decorative.

These examples pair a small diff that violates one specific knowledge base
entry with a review that names the guideline, so the retrieved block becomes
load-bearing. `topic` matches a KNOWLEDGE_BASE topic exactly so train.py can
guarantee the relevant entry is in context.

Substitution is deterministic by variant index, and every diff varies on at
least two axes so seeds produce a balanced number of distinct examples.
"""

from dataclasses import dataclass, field

POOLS = {
    "__FUNC__": ["fetch_record", "load_entry", "get_item", "read_row", "lookup_value",
                 "resolve_target", "collect_data", "pull_record", "find_entry",
                 "select_row", "retrieve_item", "query_store"],
    "__VAR__": ["user_id", "record_key", "item_ref", "target_id", "entry_name",
                "lookup_key", "object_id", "resource_ref", "row_key", "handle_id"],
    "__TABLE__": ["users", "accounts", "sessions", "records", "profiles", "orders",
                  "tokens", "documents"],
    "__MODULE__": ["storage", "registry", "handlers", "loaders", "services",
                   "adapters", "gateway", "workers"],
    "__CLASS__": ["recordStore", "dataHandler", "itemCache", "entryManager",
                  "resultBuffer", "tokenRegistry", "queryBuilder", "sessionTracker",
                  "payloadParser", "configLoader"],
    "__ATTR__": ["items", "entries", "records", "cache", "buffer", "values"],
    "__PW__": ["password", "raw_password", "user_password", "plaintext_password",
               "supplied_password", "candidate_password"],
    "__SUPPLIED__": ["supplied_token", "provided_token", "candidate_token",
                     "incoming_token", "client_token", "request_token"],
    "__STORED__": ["stored_token", "expected_token", "session_token",
                   "known_token", "server_token", "saved_token"],
    "__PAYLOAD__": ["payload", "raw_bytes", "message_body", "cached_blob",
                    "serialized_data", "stored_value"],
    "__MODEL__": ["Record", "Document", "Invoice", "Profile", "Order", "Report"],
    "__SECRET__": ["SECRET_KEY", "SIGNING_KEY", "JWT_SECRET", "SESSION_SECRET",
                   "ENCRYPTION_KEY", "HMAC_KEY"],
    "__TOKENVAL__": ["ak_live_8f2b91c4de7a", "sk_live_41d7be093caa",
                     "tok_live_77aa1fe2b930", "key_live_0c93ab7d41fe",
                     "api_live_b82df0197eac", "prod_5fa1cc830b27"],
    "__CAMELFUNC__": ["getRecordData", "fetchUserInfo", "loadItemList",
                      "buildQueryString", "parseInputValue", "handleRequestData",
                      "computeTotalCount", "mergeResultSets"],
    "__CAMELVAR__": ["recordId", "userName", "itemCount", "inputValue",
                     "targetPath", "resultKey", "sourceRef", "batchIndex"],
    "__CAMELFLAG__": ["includeMeta", "skipCache", "forceReload", "returnRaw",
                      "allowPartial", "stripEmpty"],
    "__CAMELRESULT__": ["recordValue", "parsedResult", "finalOutput",
                        "mergedData", "computedTotal", "resolvedEntry"],
    "__CONSTA__": ["max_retry_count", "chunk_size_bytes", "cache_ttl_seconds",
                   "max_connections", "buffer_limit", "worker_count"],
    "__CONSTB__": ["default_timeout_seconds", "poll_interval_seconds",
                   "batch_limit", "retry_backoff_factor", "page_size",
                   "flush_interval_seconds"],
    "__PREFIX__": ["/api/", "/admin/", "/static/", "/v2/", "/internal/", "/auth/"],
    "__TYPE__": ["int", "str", "dict", "list", "float"],
    "__LIST__": ["items", "entries", "results", "rows", "matches", "candidates"],
}

# Coprime-ish strides so placeholders advance independently.
STRIDES = {
    "__FUNC__": 1, "__VAR__": 3, "__TABLE__": 5, "__MODULE__": 7, "__CLASS__": 1,
    "__ATTR__": 5, "__PW__": 1, "__SUPPLIED__": 1, "__STORED__": 5,
    "__PAYLOAD__": 5, "__MODEL__": 5, "__SECRET__": 1, "__TOKENVAL__": 5,
    "__CAMELFUNC__": 1, "__CAMELVAR__": 3, "__CAMELFLAG__": 5,
    "__CAMELRESULT__": 1, "__CONSTA__": 1, "__CONSTB__": 5, "__PREFIX__": 5,
    "__TYPE__": 3, "__LIST__": 5,
}


@dataclass
class Seed:
    topic: str          # must match a KNOWLEDGE_BASE topic exactly
    path: str
    diff: str
    reviews: list = field(default_factory=list)


SEEDS = [
    Seed(
        topic="Injection",
        path="src/__MODULE__/queries.py",
        diff="""@@ -12,0 +13,4 @@
+def __FUNC__(__VAR__):
+    query = "SELECT * FROM __TABLE__ WHERE id = '" + __VAR__ + "'"
+    return db.execute(query)
""",
        reviews=[
            "`__VAR__` is concatenated straight into the SQL string, so any value containing a quote can alter the query. This is the injection pattern the guidelines call out - untrusted data reaching an interpreter as part of a command. Use a parameterized query instead, passing `__VAR__` as a bound parameter rather than building the statement text.",
            "This builds the query by string concatenation with caller-supplied input, which allows SQL injection against the `__TABLE__` table. Pass the value as a query parameter so the driver escapes it.",
            "Injection risk. `__VAR__` comes from the caller and is embedded directly in the query, so the interpreter can be tricked into running something other than the intended statement. Switch to a parameterized query.",
        ],
    ),
    Seed(
        topic="Injection",
        path="src/__MODULE__/tasks.py",
        diff="""@@ -8,0 +9,3 @@
+def __FUNC__(__VAR__):
+    os.system("tar -czf backup.tgz " + __VAR__)
""",
        reviews=[
            "`__VAR__` is interpolated into a shell command, so a value containing `;` or backticks runs arbitrary commands. This is OS command injection. Use `subprocess.run` with an argument list and `shell=False`, which never hands the string to a shell.",
            "Passing caller input into `os.system` lets untrusted data reach the shell as part of a command. Prefer `subprocess.run([...])` so arguments go directly to the process.",
            "This is a command injection path - the guidelines flag untrusted data sent to an interpreter, and the shell is one. Replace `os.system` with `subprocess.run` taking a list of arguments.",
        ],
    ),
    Seed(
        topic="Cryptographic Failures",
        path="src/__MODULE__/auth.py",
        diff="""@@ -20,0 +21,3 @@
+def __FUNC__(__PW__):
+    return hashlib.md5(__PW__.encode()).hexdigest()
""",
        reviews=[
            "MD5 is a fast general-purpose hash, not a password hash, and it has known collision weaknesses. Digests stored this way are cheap to brute force. Use bcrypt, scrypt, or Argon2 with a per-password salt.",
            "Hashing `__PW__` with MD5 is a cryptographic failure - the algorithm is both broken and far too fast for this purpose. Switch to bcrypt or Argon2, which are deliberately slow and salted.",
            "This stores passwords under an unsuitable algorithm. MD5 offers no work factor and no salt, so an attacker holding the digests recovers passwords quickly.",
        ],
    ),
    Seed(
        topic="Cryptographic Failures",
        path="src/__MODULE__/config.py",
        diff="""@@ -3,0 +4,2 @@
+__SECRET__ = "prod-signing-value-do-not-share"
+API_TOKEN = "__TOKENVAL__"
""",
        reviews=[
            "`__SECRET__` and a live API token are committed in source here. Anyone with repository access, including its history after the fact, has the credentials. Load both from environment variables or a secrets manager.",
            "Hardcoding `__SECRET__` and a production token in a tracked file exposes them permanently - deleting the lines later does not remove them from git history. Read them from the environment at startup and rotate what has already been committed.",
            "These are production credentials in version control, which the cryptographic failures guidance warns against. Move them to environment configuration.",
        ],
    ),
    Seed(
        topic="Identification and Authentication Failures",
        path="src/__MODULE__/session.py",
        diff="""@@ -15,0 +16,3 @@
+def __FUNC__(__SUPPLIED__, __STORED__):
+    return __SUPPLIED__ == __STORED__
""",
        reviews=[
            "Comparing secrets with `==` short-circuits on the first differing byte, which leaks length and prefix information through timing. Use `hmac.compare_digest(__SUPPLIED__, __STORED__)`, which compares in constant time.",
            "This is a token comparison, so an ordinary equality check is a timing side channel that can be used to recover `__STORED__` incrementally. Swap in `hmac.compare_digest`.",
            "Token verification should not use `==`. The comparison time varies with how much of the value matched. `hmac.compare_digest` avoids that.",
        ],
    ),
    Seed(
        topic="Server-Side Request Forgery",
        path="src/__MODULE__/fetcher.py",
        diff="""@@ -10,0 +11,3 @@
+def __FUNC__(__VAR__):
+    response = requests.get(__VAR__, timeout=10)
+    return response.json()
""",
        reviews=[
            "`__VAR__` is a caller-supplied URL fetched without validation, so the server can be pointed at internal addresses such as link-local metadata endpoints or services behind the firewall. Validate it against an allowlist of permitted hosts and schemes first.",
            "This is a server-side request forgery path - the request target comes entirely from input. Restrict the scheme to https and check the resolved host against an allowlist before issuing the request.",
            "Fetching an arbitrary caller-supplied URL lets the request reach internal resources the caller could not reach directly. Validate and allowlist the destination.",
        ],
    ),
    Seed(
        topic="Software and Data Integrity Failures",
        path="src/__MODULE__/cache.py",
        diff="""@@ -18,0 +19,3 @@
+def __FUNC__(__PAYLOAD__):
+    return pickle.loads(__PAYLOAD__)
""",
        reviews=[
            "`pickle.loads` executes code during deserialization, so any `__PAYLOAD__` that is not fully trusted becomes arbitrary code execution. Use a data-only format such as JSON, or verify a signature over the bytes before unpickling.",
            "Deserializing untrusted data with pickle is an integrity failure - the format can run arbitrary constructors on load. Switch to JSON for untrusted input.",
            "This unpickles bytes from outside the application. Pickle is not a safe parser for untrusted data; authenticate the payload first or change format.",
        ],
    ),
    Seed(
        topic="Security Logging and Monitoring Failures",
        path="src/__MODULE__/worker.py",
        diff="""@@ -25,0 +26,6 @@
+def __FUNC__(__VAR__):
+    try:
+        return process_payment(__VAR__)
+    except Exception:
+        pass
+    return None
""",
        reviews=[
            "A failed payment is swallowed silently - no log, no metric, no re-raise. Failures in a security-relevant path become invisible, which is exactly the monitoring gap the guidelines describe. Log the exception with `__VAR__` for context before handling it.",
            "Catching and discarding the exception means nothing records that this failed. At minimum log the error with the identifier involved so repeated failures are detectable.",
            "This hides errors in a sensitive operation. Log the exception rather than passing, otherwise failures leave no trace to investigate.",
        ],
    ),
    Seed(
        topic="Broken Access Control",
        path="src/__MODULE__/views.py",
        diff="""@@ -30,0 +31,4 @@
+def __FUNC__(request, __VAR__):
+    record = __MODEL__.objects.get(id=__VAR__)
+    return JsonResponse(record.to_dict())
""",
        reviews=[
            "The `__MODEL__` is fetched by id with no check that the requesting user may see it, so changing the id in the URL returns someone else's data. Filter the lookup by the authenticated user, or check ownership before returning the payload.",
            "This is a broken access control pattern - authorization is never evaluated, only authentication is assumed. Scope the query to the current user rather than trusting `__VAR__`.",
            "Any caller can read any `__MODEL__` by guessing an id. Add an ownership or permission check between the lookup and the response.",
        ],
    ),
    Seed(
        topic="Function and Variable Naming",
        path="src/__MODULE__/helpers.py",
        diff="""@@ -5,0 +6,3 @@
+def __CAMELFUNC__(__CAMELVAR__, __CAMELFLAG__):
+    __CAMELRESULT__ = lookup(__CAMELVAR__)
+    return __CAMELRESULT__
""",
        reviews=[
            "`__CAMELFUNC__`, `__CAMELVAR__`, `__CAMELFLAG__`, and `__CAMELRESULT__` are camelCase. Python convention is lowercase with underscores for function and variable names, so these should be converted to snake_case.",
            "Naming here follows camelCase rather than the snake_case convention. Rename the function and its parameters to lowercase-with-underscores for consistency.",
            "Function and variable names should use lowercase words separated by underscores. `__CAMELFUNC__` and `__CAMELRESULT__` in particular read as Java rather than Python.",
        ],
    ),
    Seed(
        topic="Class Naming",
        path="src/__MODULE__/models.py",
        diff="""@@ -2,0 +3,3 @@
+class __CLASS__:
+    def __init__(self):
+        self.__ATTR__ = {}
""",
        reviews=[
            "Class names should use CapWords. `__CLASS__` starts lowercase, so it reads as a function or variable at the call site.",
            "`__CLASS__` does not follow the CapWords convention for class names. Capitalize each word so it is distinguishable from a callable.",
            "Rename `__CLASS__` to CapWords form so it is visually distinct from functions.",
        ],
    ),
    Seed(
        topic="Constants",
        path="src/__MODULE__/settings.py",
        diff="""@@ -1,0 +2,2 @@
+__CONSTA__ = 5
+__CONSTB__ = 30
""",
        reviews=[
            "`__CONSTA__` and `__CONSTB__` are module-level constants, so they should be written in all caps with underscores. As written they read as mutable module state.",
            "Module constants use uppercase naming by convention. Lowercase here suggests these are meant to be reassigned at runtime.",
            "Rename `__CONSTA__` and `__CONSTB__` to uppercase to mark them as constants rather than ordinary module variables.",
        ],
    ),
    Seed(
        topic="Exception Handling Specificity",
        path="src/__MODULE__/loader.py",
        diff="""@@ -14,0 +15,6 @@
+def __FUNC__(raw):
+    try:
+        __VAR__ = json.loads(raw)
+    except:
+        __VAR__ = {}
+    return __VAR__
""",
        reviews=[
            "A bare `except:` catches everything, including `KeyboardInterrupt` and `SystemExit`, so it swallows conditions that should propagate. Catch `json.JSONDecodeError` specifically, since that is the failure actually being handled.",
            "This catches every exception type rather than the one that can realistically occur. Narrow it to `json.JSONDecodeError` so genuine bugs are not silently turned into an empty dict.",
            "Bare except clauses hide unrelated failures. Name the specific exception being guarded against here.",
        ],
    ),
    Seed(
        topic="Context Managers",
        path="src/__MODULE__/io_utils.py",
        diff="""@@ -9,0 +10,4 @@
+def __FUNC__(__VAR__):
+    f = open(__VAR__, "r", encoding="utf-8")
+    contents = f.read()
+    return contents
""",
        reviews=[
            "The file is never closed, and if `read()` raises the handle leaks. Use `with open(__VAR__, \"r\", encoding=\"utf-8\") as f:` so it is closed on every path out of the function.",
            "Open the file with a `with` statement. As written the handle stays open until garbage collection, which is non-deterministic and leaks under errors.",
            "This should use a context manager so the file is reliably closed even when an exception occurs mid-read.",
        ],
    ),
    Seed(
        topic="Comparing to None and Booleans",
        path="src/__MODULE__/validate.py",
        diff="""@@ -6,0 +7,4 @@
+def __FUNC__(__VAR__):
+    if __VAR__ == None:
+        return False
+    return __VAR__.is_active == True
""",
        reviews=[
            "Comparisons to singletons should use `is`. Write `if __VAR__ is None:`, and drop the `== True` entirely - it adds nothing and misbehaves on truthy non-boolean values.",
            "`__VAR__ == None` should be `__VAR__ is None`, and comparing a boolean attribute against `True` is redundant.",
            "Use identity comparison for `None` here, and compare booleans by truthiness rather than against `True`.",
        ],
    ),
    Seed(
        topic="isinstance Over Type Comparison",
        path="src/__MODULE__/coerce.py",
        diff="""@@ -11,0 +12,4 @@
+def __FUNC__(__VAR__):
+    if type(__VAR__) == __TYPE__:
+        return __VAR__
+    return __TYPE__(__VAR__)
""",
        reviews=[
            "`type(__VAR__) == __TYPE__` fails for subclasses, so a legitimate subclass instance takes the wrong branch. Use `isinstance(__VAR__, __TYPE__)`.",
            "Prefer `isinstance` over comparing `type()` directly - the current form rejects valid subclasses.",
            "Type comparison here should be `isinstance(__VAR__, __TYPE__)`, which handles inheritance correctly.",
        ],
    ),
    Seed(
        topic="Empty Sequence Checks",
        path="src/__MODULE__/collect.py",
        diff="""@@ -7,0 +8,4 @@
+def __FUNC__(__LIST__):
+    if len(__LIST__) == 0:
+        return None
+    return __LIST__[0]
""",
        reviews=[
            "Empty sequences are falsy, so `if not __LIST__:` is the idiomatic check and avoids computing the length. It also works for iterables that are not sized.",
            "Use truthiness for the empty check - `if not __LIST__:` - rather than comparing the length to zero.",
            "`len(__LIST__) == 0` can be simplified to `not __LIST__`, the conventional form for this check.",
        ],
    ),
    Seed(
        topic="startswith and endswith",
        path="src/__MODULE__/paths.py",
        diff="""@@ -4,0 +5,4 @@
+def __FUNC__(__VAR__):
+    if __VAR__[:5] == "__PREFIX__":
+        return True
+    return False
""",
        reviews=[
            "Slicing to test a prefix silently misbehaves when the string is shorter than the slice. `__VAR__.startswith(\"__PREFIX__\")` is clearer and correct for every input length.",
            "Use `startswith` for this prefix check rather than comparing a slice - more readable and less error prone on short strings.",
            "This prefix test should be `__VAR__.startswith(\"__PREFIX__\")`.",
        ],
    ),
    Seed(
        topic="Lambda Assignment",
        path="src/__MODULE__/transform.py",
        diff="""@@ -3,0 +4,2 @@
+__FUNC__ = lambda __VAR__: __VAR__.strip().lower()
""",
        reviews=[
            "Binding a lambda to a name gives the function object the name `<lambda>`, which makes tracebacks harder to read. Use a `def` statement so `__FUNC__` carries a real name.",
            "Assigning a lambda to an identifier should be a `def` instead - the resulting object is otherwise anonymous in stack traces and introspection.",
            "Prefer `def __FUNC__(__VAR__):` here. The lambda form loses the name where it matters most, in error output.",
        ],
    ),
]


def _substitute(text, variant):
    for token, pool in POOLS.items():
        if token in text:
            index = (variant * STRIDES[token]) % len(pool)
            text = text.replace(token, pool[index])
    return text


def generate_synthetic_examples(target_per_seed=18, max_attempts=200):
    """
    Build guideline-grounded examples by substituting identifiers into each
    seed. Returns dicts shaped like the scraped dataset rows, plus a `topic`
    field naming the KNOWLEDGE_BASE entry the review cites.
    """
    examples = []

    for seed in SEEDS:
        seen = set()
        variant = 0
        while len(seen) < target_per_seed and variant < max_attempts:
            diff = _substitute(seed.diff, variant)
            if diff not in seen:
                seen.add(diff)
                examples.append({
                    "file_path": _substitute(seed.path, variant),
                    "diff_context": diff,
                    "review_text": _substitute(seed.reviews[variant % len(seed.reviews)], variant),
                    "topic": seed.topic,
                })
            variant += 1

    return examples


if __name__ == "__main__":
    from collections import Counter

    generated = generate_synthetic_examples()
    print(f"generated {len(generated)} examples across {len(SEEDS)} seeds")
    print()
    for topic, count in Counter(e["topic"] for e in generated).most_common():
        print(f"  {topic:<45} {count}")
    print()
    print("--- sample ---")
    for sample in (generated[0], generated[len(generated) // 2]):
        print(f"file_path: {sample['file_path']}")
        print(f"topic    : {sample['topic']}")
        print(sample["diff_context"])
        print(sample["review_text"])
        print()