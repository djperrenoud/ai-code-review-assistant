"""
A chunked knowledge base built from PEP 8 (public domain) and OWASP Top 10
security categories, used as retrieval context for code review generation.
Each entry is one topic/section, ready to be embedded and stored in Chroma.
"""

PEP8_CHUNKS = [
    {
        "source": "PEP 8",
        "topic": "Indentation",
        "text": "Use 4 spaces per indentation level. Continuation lines should align wrapped elements either vertically using Python's implicit line joining inside parentheses, brackets and braces, or using a hanging indent.",
    },
    {
        "source": "PEP 8",
        "topic": "Tabs or Spaces",
        "text": "Spaces are the preferred indentation method. Tabs should be used solely to remain consistent with code that is already indented with tabs. Python disallows mixing tabs and spaces for indentation.",
    },
    {
        "source": "PEP 8",
        "topic": "Maximum Line Length",
        "text": "Limit all lines to a maximum of 79 characters. For flowing long blocks of text with fewer structural restrictions (docstrings or comments), the line length should be limited to 72 characters.",
    },
    {
        "source": "PEP 8",
        "topic": "Line Breaks and Binary Operators",
        "text": "Following the tradition from mathematics, it is now recommended to break before binary operators, which usually results in more readable code: operators stay aligned with their operands rather than scattered across different columns.",
    },
    {
        "source": "PEP 8",
        "topic": "Blank Lines",
        "text": "Surround top-level function and class definitions with two blank lines. Method definitions inside a class are surrounded by a single blank line. Use blank lines in functions, sparingly, to indicate logical sections.",
    },
    {
        "source": "PEP 8",
        "topic": "Source File Encoding",
        "text": "Code in the core Python distribution should always use UTF-8, and should not have an encoding declaration.",
    },
    {
        "source": "PEP 8",
        "topic": "Import Organization",
        "text": "Imports should usually be on separate lines and always be put at the top of the file. Imports should be grouped in order: standard library imports, related third party imports, then local application/library specific imports, with a blank line between each group.",
    },
    {
        "source": "PEP 8",
        "topic": "Wildcard Imports",
        "text": "Wildcard imports (from module import *) should be avoided, as they make it unclear which names are present in the namespace, confusing both readers and many automated tools.",
    },
    {
        "source": "PEP 8",
        "topic": "String Quotes",
        "text": "Single-quoted and double-quoted strings are the same in Python; pick a rule and stick to it. When a string contains one quote character, use the other to avoid backslashes. For triple-quoted strings, always use double quote characters.",
    },
    {
        "source": "PEP 8",
        "topic": "Whitespace Pet Peeves",
        "text": "Avoid extraneous whitespace immediately inside parentheses, brackets, or braces; immediately before a comma, semicolon, or colon; and immediately before the open parenthesis that starts a function call, indexing, or slicing.",
    },
    {
        "source": "PEP 8",
        "topic": "Whitespace Around Operators",
        "text": "Always surround binary operators (assignment, augmented assignment, comparisons, booleans) with a single space on either side. Never use more than one space, and always have the same amount of whitespace on both sides of a binary operator.",
    },
    {
        "source": "PEP 8",
        "topic": "Keyword Argument Spacing",
        "text": "Don't use spaces around the = sign when used to indicate a keyword argument or a default value for an unannotated function parameter. When combining an argument annotation with a default value, do use spaces around the = sign.",
    },
    {
        "source": "PEP 8",
        "topic": "Compound Statements",
        "text": "Compound statements (multiple statements on the same line) are generally discouraged. Avoid putting if/for/while with a small body on the same line.",
    },
    {
        "source": "PEP 8",
        "topic": "Trailing Commas",
        "text": "Trailing commas are usually optional, except they are mandatory when making a tuple of one element. It does not make sense to have a trailing comma on the same line as the closing delimiter.",
    },
    {
        "source": "PEP 8",
        "topic": "Comments",
        "text": "Comments that contradict the code are worse than no comments. Comments should be complete sentences, with the first word capitalized unless it's a lowercase identifier. Keep comments up-to-date when code changes.",
    },
    {
        "source": "PEP 8",
        "topic": "Inline Comments",
        "text": "Use inline comments sparingly. An inline comment should be separated by at least two spaces from the statement, and start with a # and a single space. Inline comments are unnecessary and distracting if they state the obvious.",
    },
    {
        "source": "PEP 8",
        "topic": "Docstrings",
        "text": "Write docstrings for all public modules, functions, classes, and methods. The closing triple-quote that ends a multiline docstring should be on a line by itself. For one-liner docstrings, keep the closing quote on the same line.",
    },
    {
        "source": "PEP 8",
        "topic": "Function and Variable Naming",
        "text": "Function names should be lowercase, with words separated by underscores as necessary to improve readability (snake_case). Variable names follow the same convention as function names.",
    },
    {
        "source": "PEP 8",
        "topic": "Class Naming",
        "text": "Class names should normally use the CapWords (CamelCase) convention. The naming convention for functions may be used instead when the interface is documented and used primarily as a callable.",
    },
    {
        "source": "PEP 8",
        "topic": "Constants",
        "text": "Constants are usually defined on a module level and written in all capital letters with underscores separating words, e.g. MAX_OVERFLOW and TOTAL.",
    },
    {
        "source": "PEP 8",
        "topic": "Exception Naming",
        "text": "Because exceptions should be classes, the class naming convention applies. Use the suffix 'Error' on exception names if the exception actually is an error. Derive exceptions from Exception rather than BaseException.",
    },
    {
        "source": "PEP 8",
        "topic": "Names to Avoid",
        "text": "Never use the characters 'l' (lowercase letter el), 'O' (uppercase letter oh), or 'I' (uppercase letter eye) as single character variable names, since in some fonts these are indistinguishable from the numerals one and zero.",
    },
    {
        "source": "PEP 8",
        "topic": "Comparing to None and Booleans",
        "text": "Comparisons to singletons like None should always be done with 'is' or 'is not', never the equality operators. Don't compare boolean values to True or False using ==; just use 'if greeting:' rather than 'if greeting == True:'.",
    },
    {
        "source": "PEP 8",
        "topic": "isinstance Over Type Comparison",
        "text": "Object type comparisons should always use isinstance() instead of comparing types directly, e.g. use 'if isinstance(obj, int):' rather than 'if type(obj) is type(1):'.",
    },
    {
        "source": "PEP 8",
        "topic": "Empty Sequence Checks",
        "text": "For sequences (strings, lists, tuples), use the fact that empty sequences are false. Prefer 'if not seq:' and 'if seq:' over 'if len(seq):' and 'if not len(seq):'.",
    },
    {
        "source": "PEP 8",
        "topic": "startswith and endswith",
        "text": "Use ''.startswith() and ''.endswith() instead of string slicing to check for prefixes or suffixes, since they are cleaner and less error prone than slicing comparisons.",
    },
    {
        "source": "PEP 8",
        "topic": "Exception Handling Specificity",
        "text": "When catching exceptions, mention specific exceptions whenever possible instead of using a bare except: clause, which will also catch SystemExit and KeyboardInterrupt and can disguise other problems.",
    },
    {
        "source": "PEP 8",
        "topic": "Minimal Try Blocks",
        "text": "For all try/except clauses, limit the try clause to the absolute minimum amount of code necessary, to avoid masking bugs that would otherwise be caught by the except clause meant for a different line.",
    },
    {
        "source": "PEP 8",
        "topic": "Context Managers",
        "text": "When a resource is local to a particular section of code, use a with statement to ensure it is cleaned up promptly and reliably after use. A try/finally statement is also acceptable.",
    },
    {
        "source": "PEP 8",
        "topic": "Consistent Return Statements",
        "text": "Be consistent in return statements: either all return statements in a function should return an expression, or none of them should, with an explicit return at the end of the function if reachable.",
    },
    {
        "source": "PEP 8",
        "topic": "Lambda Assignment",
        "text": "Always use a def statement instead of an assignment statement that binds a lambda expression directly to an identifier, since the def form gives the resulting function object a proper name for tracebacks.",
    },
]

OWASP_TOP_10_CHUNKS = [
    {
        "source": "OWASP Top 10",
        "topic": "Broken Access Control",
        "text": "Access control enforces policy such that users cannot act outside of their intended permissions. Failures typically lead to unauthorized information disclosure, modification, or destruction of data, or performing a business function outside the user's limits.",
    },
    {
        "source": "OWASP Top 10",
        "topic": "Cryptographic Failures",
        "text": "Failures related to cryptography (or lack thereof) often lead to exposure of sensitive data. This includes transmitting data in clear text, using old or weak cryptographic algorithms, and using default or weak cryptographic keys.",
    },
    {
        "source": "OWASP Top 10",
        "topic": "Injection",
        "text": "Injection flaws, such as SQL, NoSQL, OS command, and LDAP injection, occur when untrusted data is sent to an interpreter as part of a command or query, tricking the interpreter into executing unintended commands or accessing data without proper authorization.",
    },
    {
        "source": "OWASP Top 10",
        "topic": "Insecure Design",
        "text": "Insecure design represents missing or ineffective control design, as distinct from implementation defects. Secure design requires threat modeling, secure design patterns, and reference architectures established during the design phase, not added afterward.",
    },
    {
        "source": "OWASP Top 10",
        "topic": "Security Misconfiguration",
        "text": "Security misconfiguration includes missing security hardening, improperly configured permissions, unnecessary features enabled, default accounts with unchanged passwords, and overly informative error messages that reveal sensitive details to attackers.",
    },
    {
        "source": "OWASP Top 10",
        "topic": "Vulnerable and Outdated Components",
        "text": "Using components (libraries, frameworks) with known vulnerabilities, or failing to scan for and patch them regularly, undermines application defenses and can enable a range of possible attacks.",
    },
    {
        "source": "OWASP Top 10",
        "topic": "Identification and Authentication Failures",
        "text": "Confirmation of a user's identity, authentication, and session management is critical. Failures include permitting weak or well-known passwords, exposing session identifiers in URLs, and not properly invalidating session tokens.",
    },
    {
        "source": "OWASP Top 10",
        "topic": "Software and Data Integrity Failures",
        "text": "Code and infrastructure that does not protect against integrity violations, such as relying on plugins or libraries from untrusted sources, or an insecure CI/CD pipeline that could allow unauthorized access or malicious code injection.",
    },
    {
        "source": "OWASP Top 10",
        "topic": "Security Logging and Monitoring Failures",
        "text": "Insufficient logging, detection, monitoring, and active response allows attackers to further attack systems, maintain persistence, and tamper with or extract data without being detected.",
    },
    {
        "source": "OWASP Top 10",
        "topic": "Server-Side Request Forgery",
        "text": "SSRF flaws occur when a web application fetches a remote resource without validating the user-supplied URL, allowing an attacker to coerce the application into sending a crafted request to an unexpected destination.",
    },
]

KNOWLEDGE_BASE = PEP8_CHUNKS + OWASP_TOP_10_CHUNKS

if __name__ == "__main__":
    print(f"Total chunks: {len(KNOWLEDGE_BASE)}")
    print(f"PEP 8 chunks: {len(PEP8_CHUNKS)}")
    print(f"OWASP chunks: {len(OWASP_TOP_10_CHUNKS)}")