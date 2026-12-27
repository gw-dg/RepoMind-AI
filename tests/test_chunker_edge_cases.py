import unittest

from app.chunker.chunk_builder import MAX_CHUNK_LINES, QUERY_MAP, chunk_file
from app.chunker.language_loader import LanguageLoader, get_loader


LANGUAGE_SAMPLES = {
    "python": ("test.py", b"import os\n\nclass Foo:\n    def bar(self, x):\n        return x + 1\n\ndef top(a):\n    return a * 2\n"),
    "javascript": ("test.js", b"import { x } from './x';\nexport class Foo { bar() { return 1; } }\nfunction baz() { return 2; }\n"),
    "typescript": ("test.ts", b"import { x } from './x';\ninterface IFoo { a: number; }\nexport class Foo implements IFoo { a = 1; bar() { return 1; } }\nfunction baz(): number { return 2; }\n"),
    "tsx": ("test.tsx", b"import React from 'react';\nexport function App() { return <div>Hello</div>; }\n"),
    "go": ("test.go", b"package main\nimport \"fmt\"\ntype User struct { Name string }\nfunc main() { fmt.Println(\"hi\") }\n"),
    "rust": ("test.rs", b"mod utils;\nstruct User { name: String }\ntrait Greet { fn hi(&self); }\nimpl Greet for User { fn hi(&self) {} }\nfn main() {}\n"),
    "java": ("Test.java", b"import java.util.List;\npublic class Test {\n    public void run() {\n        System.out.println(\"hi\");\n    }\n}\n"),
    "c": ("test.c", b"#include <stdio.h>\nstruct Point { int x; int y; };\nint add(int a, int b) { return a + b; }\n"),
    "cpp": ("test.cpp", b"#include <iostream>\nclass Greeter { public: void hi() {} };\nint add(int a, int b) { return a + b; }\n"),
    "csharp": ("Test.cs", b"using System;\npublic class Foo {\n    public void Bar() { Console.WriteLine(\"hi\"); }\n}\n"),
    "ruby": ("test.rb", b"require 'json'\nclass Foo\n  def bar\n    1 + 1\n  end\nend\n"),
    "php": ("test.php", b"<?php\nnamespace App;\nuse Foo\\Bar;\nclass Baz {\n    public function run() { return 1; }\n}\n"),
    "kotlin": ("Test.kt", b"class Foo {\n    fun bar(): Int { return 1 }\n}\nfun main() {}\n"),
    "scala": ("Test.scala", b"import scala.util.Try\nclass Foo {\n  def bar(): Int = 1\n}\n"),
    "swift": ("Test.swift", b"import Foundation\nclass Foo {\n    func bar() -> Int { return 1 }\n}\n"),
    "bash": ("test.sh", b"#!/bin/bash\nMY_VAR=123\nhello() {\n  echo \"hi\"\n}\n"),
    "sql": ("test.sql", b"CREATE TABLE users (id INT PRIMARY KEY, name TEXT);\nCREATE VIEW active_users AS SELECT * FROM users;\n"),
    "css": ("test.css", b"body {\n  color: red;\n  margin: 0;\n}\n"),
    "html": ("test.html", b"<html><body><h1>Hello</h1></body></html>\n"),
    "yaml": ("test.yaml", b"name: repomind\nversion: 1\nservices:\n  api: true\n"),
    "markdown": ("README.md", b"# Title\n\nSome text.\n\n```python\ndef x():\n    pass\n```\n"),
}


class TestChunkerEdgeCases(unittest.TestCase):
    def test_all_configured_languages_parse_without_crashing(self):
        """Every language in LANGUAGE_SAMPLES should load a parser and produce chunks without raising."""
        loader = get_loader()
        for lang, (filename, code) in LANGUAGE_SAMPLES.items():
            with self.subTest(language=lang):
                detected = LanguageLoader.detect_language(filename)
                self.assertEqual(detected, lang)
                self.assertTrue(
                    loader.is_language_available(lang),
                    f"Language grammar for {lang} is not available",
                )
                chunks = chunk_file(filename, code)
                self.assertIsInstance(chunks, list)
                # Note: tsx is in LanguageLoader but missing from QUERY_MAP!
                if lang in QUERY_MAP:
                    self.assertGreater(
                        len(chunks), 0, f"Expected >0 chunks for {lang} ({filename})"
                    )

    def test_tsx_has_query_map_entry(self):
        """Regression: .tsx files detected as 'tsx' should have a QUERY_MAP entry so they aren't skipped."""
        chunks = chunk_file("Component.tsx", LANGUAGE_SAMPLES["tsx"][1])
        self.assertGreater(len(chunks), 0, "TSX files should not return [] due to missing QUERY_MAP['tsx']")

    def test_empty_and_whitespace_files(self):
        self.assertEqual(chunk_file("empty.py", b""), [])
        self.assertEqual(chunk_file("spaces.py", b"   \n\n  \t\n"), [])

    def test_non_utf8_bytes_do_not_crash(self):
        raw = b"# \xff\xfe\xfd\ndef hello():\n    return 1\n"
        chunks = chunk_file("bad_enc.py", raw)
        self.assertTrue(any(c.name == "hello" for c in chunks))

    def test_syntax_error_file_does_not_crash(self):
        raw = b"def broken(:\n    pass\n\ndef valid():\n    return 42\n"
        chunks = chunk_file("broken.py", raw)
        self.assertIsInstance(chunks, list)

    def test_large_function_is_split_with_accurate_lines(self):
        body = "\n".join(f"    x_{i} = {i}" for i in range(MAX_CHUNK_LINES + 25))
        code = f"def huge_func():\n{body}\n".encode("utf-8")
        chunks = chunk_file("huge.py", code)
        fn_chunks = [c for c in chunks if c.element_type == "function"]
        self.assertGreaterEqual(len(fn_chunks), 2)
        self.assertIn("(part 1/", fn_chunks[0].name)
        self.assertEqual(fn_chunks[0].start_line, 1)
        self.assertEqual(fn_chunks[1].start_line, MAX_CHUNK_LINES + 1)

    def test_parent_class_detection(self):
        code = b"class MyService:\n    def handle(self):\n        return True\n"
        chunks = chunk_file("service.py", code)
        methods = [c for c in chunks if c.element_type == "function" and c.name == "handle"]
        self.assertEqual(len(methods), 1)
        self.assertEqual(methods[0].parent, "MyService")


if __name__ == "__main__":
    unittest.main()
